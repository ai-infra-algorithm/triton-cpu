#ifndef STRUCTURED_TO_MEMREF_CONVERSION_PASSES
#define STRUCTURED_TO_MEMREF_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def StructuredToMemref : Pass<"structured-to-memref", "mlir::ModuleOp"> {
  let summary = "Convert triton structured pointer ops to memref";
}

////// ACL OPT START //////
def EliminateRedundantVectorTransfers : Pass<"triton-cpu-eliminate-redundant-vector-transfers", "mlir::func::FuncOp"> {
    let summary = "Eliminate redundant vector transfer operations.";
    let description = [{}];

    let constructor = "triton::createEliminateRedundantVectorTransfers()";

    let dependentDialects = ["mlir::vector::VectorDialect",
                             "mlir::bufferization::BufferizationDialect",
                             "mlir::memref::MemRefDialect"];
}

def EliminateRedundantMemrefCopy : Pass<"triton-cpu-eliminate-redundant-memref-copy", "mlir::func::FuncOp"> {
    let summary = "Eliminate redundant memref.copy and alloc operations.";
    let description = [{}];

    let constructor = "triton::createEliminateRedundantMemrefCopy()";

    let dependentDialects = ["mlir::vector::VectorDialect",
                             "mlir::memref::MemRefDialect",
                             "mlir::linalg::LinalgDialect"];
}
////// ACL OPT END //////

#endif
