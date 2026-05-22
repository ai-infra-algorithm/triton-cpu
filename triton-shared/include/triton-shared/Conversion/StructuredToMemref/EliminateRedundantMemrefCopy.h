#ifndef TRITON_CONVERSION_ELIMINATEREDUNDANTMEMREFCOPY_ELIMINATEREDUNDANTMEMREFCOPY_H
#define TRITON_CONVERSION_ELIMINATEREDUNDANTMEMREFCOPY_ELIMINATEREDUNDANTMEMREFCOPY_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace triton {

std::unique_ptr<OperationPass<func::FuncOp>> createEliminateRedundantMemrefCopy();

} // namespace triton
} // namespace mlir

#endif // TRITON_CONVERSION_ELIMINATEREDUNDANTMEMREFCOPY_ELIMINATEREDUNDANTMEMREFCOPY_H