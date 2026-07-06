#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir {
namespace triton {

#define GEN_PASS_DEF_ELIMINATEREDUNDANTMEMREFCOPY
#include "triton-shared/Conversion/StructuredToMemref/Passes.h.inc"

namespace {
static memref::ReinterpretCastOp
findInputCastViaMemrefCopy(memref::AllocOp allocOp) {
  for (Operation *user : allocOp->getUsers()) {
    auto dstSv = dyn_cast<memref::SubViewOp>(user);
    if (!dstSv)
      continue;
    for (Operation *svUser : dstSv->getUsers()) {
      auto copyOp = dyn_cast<memref::CopyOp>(svUser);
      if (!copyOp || copyOp.getTarget() != dstSv.getResult())
        continue;
      auto srcSv = copyOp.getSource().getDefiningOp<memref::SubViewOp>();
      if (!srcSv)
        continue;
      auto rc = srcSv.getSource().getDefiningOp<memref::ReinterpretCastOp>();
      if (rc)
        return rc;
    }
  }
  return nullptr;
}

static memref::ReinterpretCastOp
findOutputCastViaLinalgCopy(memref::AllocOp allocOp) {
  auto allocType = cast<MemRefType>(allocOp.getResult().getType());
  if (allocType.getRank() != 1)
    return nullptr;
  int64_t allocStaticSize = allocType.getDimSize(0);
  if (ShapedType::isDynamic(allocStaticSize))
    return nullptr;

  for (Operation *user : allocOp->getUsers()) {
    auto subview = dyn_cast<memref::SubViewOp>(user);
    if (!subview)
      continue;
    for (Operation *svUser : subview->getUsers()) {
      auto copyOp = dyn_cast<linalg::CopyOp>(svUser);
      if (!copyOp || copyOp.getInputs()[0] != subview.getResult())
        continue;
      auto svType = dyn_cast<MemRefType>(subview.getResult().getType());
      if (!svType || svType.getRank() != 1)
        continue;
      int64_t svSize = svType.getDimSize(0);
      if (ShapedType::isDynamic(svSize) || svSize != allocStaticSize)
        continue;
      auto outSv = copyOp.getOutputs()[0].getDefiningOp<memref::SubViewOp>();
      if (!outSv)
        continue;
      auto rc = outSv.getSource().getDefiningOp<memref::ReinterpretCastOp>();
      if (rc)
        return rc;
    }
  }
  return nullptr;
}

static bool hoistCastBeforeIfNeeded(PatternRewriter &rewriter,
                                    Operation *castOp, Operation *targetOp) {
  Block *castBlock = castOp->getBlock();

  if (castBlock == targetOp->getBlock()) {
    for (auto &op : *castBlock) {
      if (&op == castOp)   return true;
      if (&op == targetOp) return false;
    }
    return false;
  }

  Operation *ancestor = targetOp;
  while (ancestor && ancestor->getBlock() != castBlock)
    ancestor = ancestor->getParentOp();
  if (!ancestor)
    return false;

  for (auto &op : *castBlock) {
    if (&op == castOp)   return true;
    if (&op == ancestor) break;
  }

  for (Value operand : castOp->getOperands()) {
    if (auto *defOp = operand.getDefiningOp()) {
      if (defOp->getBlock() == castBlock) {
        bool defBeforeAncestor = false;
        for (auto &op : *castBlock) {
          if (&op == defOp)    { defBeforeAncestor = true; break; }
          if (&op == ancestor) break;
        }
        if (!defBeforeAncestor)
          return false;
      }
    }
  }
  rewriter.moveOpBefore(castOp, ancestor);
  return true;
}

static bool allocAndCastShapeMatch(memref::AllocOp allocOp,
                                   memref::ReinterpretCastOp castOp) {
  auto allocType = dyn_cast<MemRefType>(allocOp.getResult().getType());
  auto castType  = dyn_cast<MemRefType>(castOp.getResult().getType());
  return allocType && castType &&
         allocType.getShape() == castType.getShape();
}

static bool linalgOpReadsValue(linalg::LinalgOp linalgOp, Value value) {
  for (OpOperand *operand : linalgOp.getDpsInputOperands())
    if (operand->get() == value)
      return true;
  return false;
}

static bool valueHasReadUsers(Value value,
                              llvm::SmallPtrSetImpl<Value> &seen) {
  if (!seen.insert(value).second)
    return false;

  for (Operation *user : value.getUsers()) {
    if (isa<vector::TransferReadOp, memref::LoadOp,
            bufferization::ToTensorOp>(user))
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
            valueHasReadUsers(result, seen))
          return true;
    }
  }
  return false;
}

static bool allocHasReadUsers(memref::AllocOp allocOp) {
  llvm::SmallPtrSet<Value, 8> seen;
  return valueHasReadUsers(allocOp.getResult(), seen);
}

static bool subviewCoversMemRefExactly(memref::SubViewOp sv,
                                       MemRefType memrefType) {
  ArrayRef<int64_t> memrefShape = memrefType.getShape();
  ArrayRef<int64_t> staticOffsets = sv.getStaticOffsets();
  ArrayRef<int64_t> staticSizes = sv.getStaticSizes();
  ArrayRef<int64_t> staticStrides = sv.getStaticStrides();

  if (staticOffsets.size() != memrefShape.size() ||
      staticSizes.size() != memrefShape.size() ||
      staticStrides.size() != memrefShape.size())
    return false;

  for (unsigned i = 0, e = memrefShape.size(); i < e; ++i) {
    if (ShapedType::isDynamic(staticOffsets[i]) || staticOffsets[i] != 0)
      return false;
    if (ShapedType::isDynamic(staticStrides[i]) || staticStrides[i] != 1)
      return false;
    if (ShapedType::isDynamic(staticSizes[i]) ||
        ShapedType::isDynamic(memrefShape[i]) ||
        staticSizes[i] != memrefShape[i])
      return false;
  }
  return true;
}

// 1) EliminateRedundantMemrefCopyPattern
//    匹配：从经由 memref.copy 填充的 alloc 中读取（transfer_read），
//    alloc 数据来自 reinterpret_cast subview
//    替换：将 transfer_read 直接重定向到源 subview
struct EliminateRedundantMemrefCopyPattern
    : public OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern<vector::TransferReadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    if (!dyn_cast<MemRefType>(readOp.getSource().getType()))
      return failure();
    auto allocOp = readOp.getSource().getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      return failure();

    memref::SubViewOp srcSubview;
    for (Operation *user : allocOp->getUsers()) {
      auto dstSv = dyn_cast<memref::SubViewOp>(user);
      if (!dstSv)
        continue;
      for (Operation *svUser : dstSv->getUsers()) {
        auto copyOp = dyn_cast<memref::CopyOp>(svUser);
        if (!copyOp || copyOp.getTarget() != dstSv.getResult())
          continue;
        auto src = copyOp.getSource().getDefiningOp<memref::SubViewOp>();
        if (!src)
          continue;
        if (!src.getSource().getDefiningOp<memref::ReinterpretCastOp>())
          continue;
        srcSubview = src;
        break;
      }
      if (srcSubview)
        break;
    }
    if (!srcSubview)
      return failure();

    DominanceInfo dominance;
    if (!dominance.dominates(srcSubview.getResult(), readOp.getOperation()))
      return failure();

    auto vectorType = readOp.getVectorType();
    SmallVector<bool> inBoundsVals(vectorType.getRank(), false);
    auto newRead = rewriter.create<vector::TransferReadOp>(
        readOp.getLoc(), vectorType, srcSubview.getResult(),
        SmallVector<Value>(readOp.getIndices()),
        readOp.getPermutationMap(), readOp.getPadding(), readOp.getMask(),
        rewriter.getBoolArrayAttr(inBoundsVals));
    rewriter.replaceOp(readOp, newRead.getResult());
    return success();
  }
};

// 2) EliminateRedundantLinalgCopyPattern
//    匹配：linalg.copy 从 alloc subview 拷到 reinterpret_cast subview，
//    且 alloc 有 transfer_write 写入结果、无外部 memref.copy 写入
//    替换：将 transfer_write 直接重定向到输出 subview，删除 linalg.copy
struct EliminateRedundantLinalgCopyPattern
    : public OpRewritePattern<linalg::CopyOp> {
  using OpRewritePattern<linalg::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    auto inputSubview =
        copyOp.getInputs()[0].getDefiningOp<memref::SubViewOp>();
    if (!inputSubview)
      return failure();
    auto allocOp =
        inputSubview.getSource().getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      return failure();

    auto outputSubview =
        copyOp.getOutputs()[0].getDefiningOp<memref::SubViewOp>();
    if (!outputSubview)
      return failure();
    auto outputCast = outputSubview.getSource()
                          .getDefiningOp<memref::ReinterpretCastOp>();
    if (!outputCast)
      return failure();

    auto allocType = dyn_cast<MemRefType>(allocOp.getResult().getType());
    auto outputCastType =
        dyn_cast<MemRefType>(outputCast.getResult().getType());
    if (!allocType || !outputCastType)
      return failure();
    if (!subviewCoversMemRefExactly(inputSubview, allocType) ||
        !subviewCoversMemRefExactly(outputSubview, outputCastType))
      return failure();

    // 若 alloc 有外部 memref.copy 写入（中转缓冲），跳过不处理
    for (Operation *user : allocOp->getUsers()) {
      if (auto cp = dyn_cast<memref::CopyOp>(user))
        if (cp.getTarget() == allocOp.getResult())
          return failure();
      if (auto sv = dyn_cast<memref::SubViewOp>(user)) {
        for (Operation *svUser : sv->getUsers()) {
          if (auto cp = dyn_cast<memref::CopyOp>(svUser))
            if (cp.getTarget() == sv.getResult())
              return failure();
        }
      }
    }

    vector::TransferWriteOp writeOp;
    for (Operation *user : allocOp->getUsers()) {
      auto write = dyn_cast<vector::TransferWriteOp>(user);
      if (write && write.getSource() == allocOp.getResult()) {
        writeOp = write;
        break;
      }
    }
    if (!writeOp)
      return failure();

    auto vectorType = writeOp.getVectorType();
    SmallVector<bool> inBoundsVals(vectorType.getRank(), false);
    rewriter.create<vector::TransferWriteOp>(
        writeOp.getLoc(), writeOp.getVector(), outputSubview.getResult(),
        SmallVector<Value>(writeOp.getIndices()),
        AffineMapAttr::get(writeOp.getPermutationMap()),
        writeOp.getMask(),
        rewriter.getBoolArrayAttr(inBoundsVals));

    rewriter.eraseOp(copyOp);
    if (writeOp->use_empty())
      rewriter.eraseOp(writeOp);
    return success();
  }
};

// 3) RedirectScalarLoadPattern
//    匹配：从 alloc 读取的 memref.load，alloc 来自 memref.copy 填充（情形 a）
//    或经 linalg.copy 写到输出 cast（情形 b）
//    替换：将 load 直接重定向到对应的 reinterpret_cast
struct RedirectScalarLoadPattern
    : public OpRewritePattern<memref::LoadOp> {
  using OpRewritePattern<memref::LoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::LoadOp loadOp,
                                PatternRewriter &rewriter) const override {
    auto allocOp = loadOp.getMemRef().getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      return failure();

    if (auto rc = findInputCastViaMemrefCopy(allocOp)) {
      if (!allocAndCastShapeMatch(allocOp, rc))
        return failure();
      rewriter.replaceOpWithNewOp<memref::LoadOp>(
          loadOp, rc.getResult(), loadOp.getIndices());
      return success();
    }

    if (auto rc = findOutputCastViaLinalgCopy(allocOp)) {
      if (!allocAndCastShapeMatch(allocOp, rc))
        return failure();
      if (!hoistCastBeforeIfNeeded(rewriter, rc.getOperation(), loadOp))
        return failure();
      rewriter.replaceOpWithNewOp<memref::LoadOp>(
          loadOp, rc.getResult(), loadOp.getIndices());
      return success();
    }

    return failure();
  }
};

// 4) RedirectScalarStorePattern
//    匹配：向 alloc 写入的 memref.store，alloc 经 linalg.copy 输出到
//    reinterpret_cast（root_scan 标量存储路径）
//    替换：将 store 直接重定向到输出 cast
struct RedirectScalarStorePattern
    : public OpRewritePattern<memref::StoreOp> {
  using OpRewritePattern<memref::StoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::StoreOp storeOp,
                                PatternRewriter &rewriter) const override {
    auto allocOp = storeOp.getMemRef().getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      return failure();

    auto rc = findOutputCastViaLinalgCopy(allocOp);
    if (!rc)
      return failure();
    if (!allocAndCastShapeMatch(allocOp, rc))
      return failure();
    if (!hoistCastBeforeIfNeeded(rewriter, rc.getOperation(), storeOp))
      return failure();

    rewriter.replaceOpWithNewOp<memref::StoreOp>(
        storeOp, storeOp.getValueToStore(), rc.getResult(),
        storeOp.getIndices());
    return success();
  }
};
// 5) EliminateTransitAllocPattern
//    匹配：linalg.copy 从 alloc subview 拷到 reinterpret_cast subview，
//    且 alloc 是纯中转缓冲（由 memref.copy 从输入填充，
//    只允许零常量 transfer_write 作为 padding 初始化，
//    无非常量 transfer_write 写入，无 transfer_read 消费者）
//    替换：生成 transfer_read 读取输入 subview + transfer_write 写到输出 subview
struct EliminateTransitAllocPattern
    : public OpRewritePattern<linalg::CopyOp> {
  using OpRewritePattern<linalg::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    auto inputSv = copyOp.getInputs()[0].getDefiningOp<memref::SubViewOp>();
    if (!inputSv)
      return failure();
    auto allocOp = inputSv.getSource().getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      return failure();

    auto outputSv = copyOp.getOutputs()[0].getDefiningOp<memref::SubViewOp>();
    if (!outputSv)
      return failure();
    if (!outputSv.getSource().getDefiningOp<memref::ReinterpretCastOp>())
      return failure();

    memref::SubViewOp srcSv;
    for (Operation *user : allocOp->getUsers()) {
      if (isa<memref::DeallocOp>(user))
        continue;
      if (isa<linalg::CopyOp>(user))
        continue;
      if (auto sv = dyn_cast<memref::SubViewOp>(user)) {
        for (Operation *svUser : sv->getUsers()) {
          if (isa<linalg::CopyOp>(svUser))
            continue;
          if (auto cp = dyn_cast<memref::CopyOp>(svUser)) {
            if (cp.getTarget() == sv.getResult()) {
              auto s = cp.getSource().getDefiningOp<memref::SubViewOp>();
              if (!s || !s.getSource().getDefiningOp<memref::ReinterpretCastOp>())
                return failure();
              srcSv = s;
              continue;
            }
          }
          if (!isa<memref::SubViewOp>(svUser))
            return failure();
        }
        continue;
      }
      if (auto tw = dyn_cast<vector::TransferWriteOp>(user)) {
        if (tw.getSource() == allocOp.getResult()) {
          if (!tw.getVector().getDefiningOp<arith::ConstantOp>())
            return failure();
          continue;
        }
      }
      if (isa<vector::TransferReadOp>(user))
        return failure();
      return failure();
    }
    if (!srcSv)
      return failure();

    auto vectorTy = VectorType::get(
        cast<MemRefType>(allocOp.getResult().getType()).getShape(),
        cast<MemRefType>(allocOp.getResult().getType()).getElementType());
    auto padVal = rewriter.create<arith::ConstantOp>(
        copyOp.getLoc(),
        rewriter.getZeroAttr(vectorTy.getElementType()));

    SmallVector<Value> zeroIdx(
        cast<MemRefType>(srcSv.getResult().getType()).getRank(),
        rewriter.create<arith::ConstantIndexOp>(copyOp.getLoc(), 0));
    SmallVector<bool> inBoundsVals(vectorTy.getRank(), false);
    auto readMap = AffineMap::getMultiDimIdentityMap(
        vectorTy.getRank(), rewriter.getContext());
    auto vec = rewriter.create<vector::TransferReadOp>(
        copyOp.getLoc(), vectorTy, srcSv.getResult(),
        zeroIdx, readMap, padVal, /*mask=*/Value{},
        rewriter.getBoolArrayAttr(inBoundsVals));

    SmallVector<Value> zeroIdxOut(
        cast<MemRefType>(outputSv.getResult().getType()).getRank(),
        rewriter.create<arith::ConstantIndexOp>(copyOp.getLoc(), 0));
    auto writeMap = AffineMap::getMultiDimIdentityMap(
        vectorTy.getRank(), rewriter.getContext());
    rewriter.create<vector::TransferWriteOp>(
        copyOp.getLoc(), vec.getResult(), outputSv.getResult(),
        zeroIdxOut,
        AffineMapAttr::get(writeMap),
        /*mask=*/Value{},
        rewriter.getBoolArrayAttr(inBoundsVals));

    rewriter.eraseOp(copyOp);
    return success();
  }
};

static bool isIdentityOffsetAndStride(memref::SubViewOp sv) {
  for (int64_t off : sv.getStaticOffsets())
    if (off != 0)
      return false;
  if (!sv.getOffsets().empty())
    return false;
  for (int64_t str : sv.getStaticStrides())
    if (str != 1)
      return false;
  if (!sv.getStrides().empty())
    return false;
  return true;
}

// 6) EliminateIdentitySubviewOfCastReadPattern
//    匹配：从 reinterpret_cast 的 subview（偏移全零、步长全一）
//    读取的 transfer_read
//    替换：将 transfer_read 直接重定向到 cast
struct EliminateIdentitySubviewOfCastReadPattern
    : public OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern<vector::TransferReadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    auto sv = readOp.getSource().getDefiningOp<memref::SubViewOp>();
    if (!sv)
      return failure();
    auto castOp = sv.getSource().getDefiningOp<memref::ReinterpretCastOp>();
    if (!castOp)
      return failure();
    if (!isIdentityOffsetAndStride(sv))
      return failure();
    auto castType = dyn_cast<MemRefType>(castOp.getResult().getType());
    if (!castType)
      return failure();
    if (!subviewCoversMemRefExactly(sv, castType))
      return failure();

    auto vectorType = readOp.getVectorType();
    SmallVector<bool> inBoundsVals(vectorType.getRank(), false);
    auto newRead = rewriter.create<vector::TransferReadOp>(
        readOp.getLoc(), vectorType, castOp.getResult(),
        SmallVector<Value>(readOp.getIndices()),
        readOp.getPermutationMap(), readOp.getPadding(), readOp.getMask(),
        rewriter.getBoolArrayAttr(inBoundsVals));
    rewriter.replaceOp(readOp, newRead.getResult());
    return success();
  }
};

// 7) EliminateIdentitySubviewOfCastWritePattern
//    匹配：向 reinterpret_cast 的 subview（偏移全零、步长全一）
//    写入的 transfer_write
//    替换：将 transfer_write 直接重定向到 cast
struct EliminateIdentitySubviewOfCastWritePattern
    : public OpRewritePattern<vector::TransferWriteOp> {
  using OpRewritePattern<vector::TransferWriteOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferWriteOp writeOp,
                                PatternRewriter &rewriter) const override {
    auto sv = writeOp.getSource().getDefiningOp<memref::SubViewOp>();
    if (!sv)
      return failure();
    auto castOp = sv.getSource().getDefiningOp<memref::ReinterpretCastOp>();
    if (!castOp)
      return failure();
    if (!isIdentityOffsetAndStride(sv))
      return failure();
    auto castType = dyn_cast<MemRefType>(castOp.getResult().getType());
    if (!castType)
      return failure();
    if (!subviewCoversMemRefExactly(sv, castType))
      return failure();

    auto vectorType = writeOp.getVectorType();
    SmallVector<bool> inBoundsVals(vectorType.getRank(), false);
    rewriter.replaceOpWithNewOp<vector::TransferWriteOp>(
        writeOp, writeOp.getVector(), castOp.getResult(),
        SmallVector<Value>(writeOp.getIndices()),
        AffineMapAttr::get(writeOp.getPermutationMap()),
        writeOp.getMask(),
        rewriter.getBoolArrayAttr(inBoundsVals));
    return success();
  }
};

// 8) RemoveDeadMemrefCopyPattern
//    删除目标为 alloc subview 的 memref.copy，
//    前提：alloc 已无任何读取用户（transfer_read 或 load）
struct RemoveDeadMemrefCopyPattern
    : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    auto destSubview =
        copyOp.getTarget().getDefiningOp<memref::SubViewOp>();
    if (!destSubview)
      return failure();
    auto allocOp =
        destSubview.getSource().getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      return failure();

    if (allocHasReadUsers(allocOp))
      return failure();

    rewriter.eraseOp(copyOp);
    return success();
  }
};

// 9) RemoveDeadLinalgCopyPattern
//    删除从 alloc subview 到 reinterpret_cast subview 的 linalg.copy，
//    前提：alloc 无 store/load 用户且无非常量 transfer_write
struct RemoveDeadLinalgCopyPattern
    : public OpRewritePattern<linalg::CopyOp> {
  using OpRewritePattern<linalg::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    auto inputSubview =
        copyOp.getInputs()[0].getDefiningOp<memref::SubViewOp>();
    if (!inputSubview)
      return failure();
    auto allocOp =
        inputSubview.getSource().getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      return failure();

    auto outputSubview =
        copyOp.getOutputs()[0].getDefiningOp<memref::SubViewOp>();
    if (!outputSubview)
      return failure();
    if (!outputSubview.getSource()
             .getDefiningOp<memref::ReinterpretCastOp>())
      return failure();

    for (Operation *user : allocOp->getUsers()) {
      if (isa<memref::DeallocOp>(user))
        continue;
      if (auto tw = dyn_cast<vector::TransferWriteOp>(user)) {
        if (tw.getSource() == allocOp.getResult()) {
          if (!tw.getVector().getDefiningOp<arith::ConstantOp>())
            return failure();
          continue;
        }
      }
      if (auto sv = dyn_cast<memref::SubViewOp>(user)) {
        for (Operation *svUser : sv->getUsers())
          if (svUser != copyOp.getOperation())
            return failure();
        continue;
      }
      return failure();
    }

    rewriter.eraseOp(copyOp);
    return success();
  }
};

// 10) CleanupDeadTransferWriteToAllocPattern
//     删除写入 alloc 的 transfer_write，
//     前提：alloc 的剩余用户只有 transfer_write 和 dealloc
struct CleanupDeadTransferWriteToAllocPattern
    : public OpRewritePattern<vector::TransferWriteOp> {
  using OpRewritePattern<vector::TransferWriteOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferWriteOp writeOp,
                                PatternRewriter &rewriter) const override {
    Value dest = writeOp.getSource();
    if (!dest.getDefiningOp<memref::AllocOp>())
      return failure();

    for (Operation *user : dest.getUsers())
      if (!isa<vector::TransferWriteOp, memref::DeallocOp>(user))
        return failure();

    rewriter.eraseOp(writeOp);
    return success();
  }
};

// 11) RemoveDeadSubviewPattern
//     删除无用户的 subview op
struct RemoveDeadSubviewPattern
    : public OpRewritePattern<memref::SubViewOp> {
  using OpRewritePattern<memref::SubViewOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::SubViewOp subviewOp,
                                PatternRewriter &rewriter) const override {
    if (subviewOp->use_empty()) {
      rewriter.eraseOp(subviewOp);
      return success();
    }
    return failure();
  }
};

// 12) CleanupUnusedAllocPattern
//     删除只剩 dealloc 用户的 alloc op（连同对应的 dealloc）
struct CleanupUnusedAllocPattern
    : public OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp allocOp,
                                PatternRewriter &rewriter) const override {
    SmallVector<Operation *> deallocOps;
    for (Operation *user : allocOp->getUsers()) {
      if (auto d = dyn_cast<memref::DeallocOp>(user))
        deallocOps.push_back(d);
      else
        return failure();
    }
    for (Operation *d : deallocOps)
      rewriter.eraseOp(d);
    rewriter.eraseOp(allocOp);
    return success();
  }
};

struct EliminateRedundantMemrefCopyPass
    : public impl::EliminateRedundantMemrefCopyBase<
          EliminateRedundantMemrefCopyPass> {
  void runOnOperation() override {
    auto funcOp = getOperation();
  
    {
      RewritePatternSet patterns(&getContext());
      patterns.add<EliminateRedundantMemrefCopyPattern>(&getContext());
      patterns.add<EliminateRedundantLinalgCopyPattern>(&getContext());
      patterns.add<RedirectScalarLoadPattern>(&getContext());
      patterns.add<RedirectScalarStorePattern>(&getContext());
      patterns.add<EliminateIdentitySubviewOfCastReadPattern>(&getContext());
      patterns.add<EliminateIdentitySubviewOfCastWritePattern>(&getContext());
      patterns.add<EliminateTransitAllocPattern>(&getContext());
      if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns)))) {
        signalPassFailure();
        return;
      }
    }

    {
      RewritePatternSet patterns(&getContext());
      patterns.add<RemoveDeadMemrefCopyPattern>(&getContext());
      patterns.add<RemoveDeadLinalgCopyPattern>(&getContext());
      if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns)))) {
        signalPassFailure();
        return;
      }
    }

    {
      RewritePatternSet patterns(&getContext());
      patterns.add<CleanupDeadTransferWriteToAllocPattern>(&getContext());
      patterns.add<CleanupUnusedAllocPattern>(&getContext());
      patterns.add<RemoveDeadSubviewPattern>(&getContext());
      if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns)))) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>>
createEliminateRedundantMemrefCopy() {
  return std::make_unique<EliminateRedundantMemrefCopyPass>();
}

} // namespace triton
} // namespace mlir
