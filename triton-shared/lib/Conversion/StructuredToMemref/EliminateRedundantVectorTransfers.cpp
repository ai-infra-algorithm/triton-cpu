#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir {
namespace triton {

#define GEN_PASS_DEF_ELIMINATEREDUNDANTVECTORTRANSFERS
#include "triton-shared/Conversion/StructuredToMemref/Passes.h.inc"

namespace {
static bool linalgOpReadsValue(linalg::LinalgOp linalgOp, Value value) {
  for (OpOperand *operand : linalgOp.getDpsInputOperands())
    if (operand->get() == value)
      return true;
  return false;
}

static bool valueHasReadUsers(Value value, Operation *ignoredUser,
                              llvm::SmallPtrSetImpl<Value> &seen) {
  if (!seen.insert(value).second)
    return false;

  for (Operation *user : value.getUsers()) {
    if (user == ignoredUser)
      continue;

    if (isa<vector::TransferReadOp, memref::LoadOp>(user))
      return true;

    if (auto copyOp = dyn_cast<memref::CopyOp>(user))
      if (copyOp.getSource() == value)
        return true;

    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(user))
      if (linalgOpReadsValue(linalgOp, value))
        return true;

    if (auto view = dyn_cast<ViewLikeOpInterface>(user)) {
      if (view.getViewSource() != value)
        continue;
      for (Value result : user->getResults())
        if (isa<MemRefType>(result.getType()) &&
            valueHasReadUsers(result, ignoredUser, seen))
          return true;
    }
  }

  return false;
}

static bool valueHasReadUsers(Value value, Operation *ignoredUser = nullptr) {
  llvm::SmallPtrSet<Value, 8> seen;
  return valueHasReadUsers(value, ignoredUser, seen);
}

struct EliminateRedundantTransferReadPattern
    : public OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern<vector::TransferReadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    auto memrefType = dyn_cast<MemRefType>(readOp.getSource().getType());
    if (!memrefType)
      return failure();

    Value memref = readOp.getSource();
    
    auto allocOp = memref.getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      return failure();

    vector::TransferWriteOp writeOp = nullptr;
    for (auto user : allocOp->getUsers()) {
      if (auto write = dyn_cast<vector::TransferWriteOp>(user)) {
        if (write.getSource() == memref) {
          writeOp = write;
          break;
        }
      }
    }

    if (!writeOp)
      return failure();

    Value writtenVector = writeOp.getVector();
    
    auto firstReadOp = writtenVector.getDefiningOp<vector::TransferReadOp>();
    if (!firstReadOp)
      return failure();

    if (readOp.getIndices().size() != writeOp.getIndices().size())
      return failure();
    
    bool indicesMatch = true;
    for (size_t i = 0; i < readOp.getIndices().size(); ++i) {
      if (readOp.getIndices()[i] != writeOp.getIndices()[i]) {
        indicesMatch = false;
        break;
      }
    }
    
    if (!indicesMatch)
      return failure();

    if (readOp.getPadding() != firstReadOp.getPadding())
      return failure();

    bool hasOtherReadUsers =
        valueHasReadUsers(memref, readOp.getOperation());
    
    rewriter.replaceOp(readOp, firstReadOp.getResult());
    
    if (!hasOtherReadUsers) {
      rewriter.eraseOp(writeOp);

      if (allocOp->use_empty()) {
        rewriter.eraseOp(allocOp);
      }
    }
    
    return success();
  }
};

struct GeneralTransferStoreLoadForwardingPattern
    : public OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern<vector::TransferReadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<MemRefType>(readOp.getSource().getType()))
      return failure();
    Value srcMemref = readOp.getSource();

    if (!srcMemref.getDefiningOp<memref::AllocOp>())
      return failure();

    vector::TransferWriteOp matchingWrite = nullptr;
    for (Operation *cursor = readOp->getPrevNode(); cursor != nullptr;
         cursor = cursor->getPrevNode()) {

      if (auto writeOp = dyn_cast<vector::TransferWriteOp>(cursor)) {
        if (writeOp.getSource() == srcMemref) {
          auto writeIdx = writeOp.getIndices();
          auto readIdx  = readOp.getIndices();
          if (writeIdx.size() == readIdx.size()) {
            bool indicesMatch = true;
            for (size_t i = 0; i < writeIdx.size(); ++i) {
              if (writeIdx[i] != readIdx[i]) {
                indicesMatch = false;
                break;
              }
            }
            if (indicesMatch)
              matchingWrite = writeOp;
          }
          break;
        }
      }

      if (cursor->getNumRegions() > 0)
        break;
    }

    if (!matchingWrite)
      return failure();

    auto inBoundsAttr = matchingWrite.getInBoundsAttr();
    if (!inBoundsAttr)
      return failure();
    for (Attribute attr : inBoundsAttr) {
      if (!cast<BoolAttr>(attr).getValue())
        return failure();
    }

    if (matchingWrite.getVectorType() != readOp.getVectorType())
      return failure();

    rewriter.replaceOp(readOp, matchingWrite.getVector());
    return success();
  }
};

struct CleanupDeadTransferWriteToAllocPattern
    : public OpRewritePattern<vector::TransferWriteOp> {
  using OpRewritePattern<vector::TransferWriteOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferWriteOp writeOp,
                                PatternRewriter &rewriter) const override {
    Value dest = writeOp.getSource();

    if (!dest.getDefiningOp<memref::AllocOp>())
      return failure();

    if (valueHasReadUsers(dest))
      return failure();

    for (Operation *user : dest.getUsers()) {
      if (!isa<vector::TransferWriteOp, memref::DeallocOp>(user))
        return failure();
    }

    rewriter.eraseOp(writeOp);
    return success();
  }
};

struct EliminateRedundantVectorTransfersPass
    : public impl::EliminateRedundantVectorTransfersBase<
          EliminateRedundantVectorTransfersPass> {
  void runOnOperation() override {
    auto funcOp = getOperation();

    RewritePatternSet patterns(&getContext());
    patterns.add<EliminateRedundantTransferReadPattern>(&getContext());
    patterns.add<GeneralTransferStoreLoadForwardingPattern>(&getContext());
    patterns.add<CleanupDeadTransferWriteToAllocPattern>(&getContext());

    if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>>
createEliminateRedundantVectorTransfers() {
  return std::make_unique<EliminateRedundantVectorTransfersPass>();
}

} // namespace triton
} // namespace mlir
