add_triton_library(StructuredToMemref
  StructuredToMemref.cpp
  StructuredToMemrefPass.cpp
  ### ACL OPT START ###
  EliminateRedundantVectorTransfers.cpp
  EliminateRedundantMemrefCopy.cpp
  ### ACL OPT END ###

  DEPENDS
  StructuredToMemrefConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRSCFTransforms
  MLIRArithDialect
  MLIRDialectUtils
  MLIRIR
  MLIRMathDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTransforms
  MLIRSupport
  TritonIR
  TritonTransforms
  TritonTilingExtIR
  TritonStructuredIR
)
