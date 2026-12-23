#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

set(TensorIOHeaders
    Einsums/TensorIO/Backing.hpp
    Einsums/TensorIO/Format.hpp
    Einsums/TensorIO/TensorFile.hpp
    Einsums/TensorIO/DistributedTensorFile.hpp
    Einsums/TensorIO/Checkpoint.hpp
    Einsums/TensorIO/Entries.hpp
    Einsums/TensorIO/GraphIO.hpp
    Einsums/TensorIO/Options.hpp
)

set(TensorIOSources
    Backing.cpp
    TensorFile.cpp
    DistributedTensorFile.cpp
    Checkpoint.cpp
    Entries.cpp
    FileLock.cpp
    InitModule.cpp
    Options.cpp
)

include(Einsums_AddModule)
einsums_add_module(
  Einsums TensorIO
  PYBIND
  SOURCES ${TensorIOSources}
  HEADERS ${TensorIOHeaders}
  MODULE_DEPENDENCIES
    Einsums_BufferAllocator
    Einsums_Comm
    Einsums_ComputeGraph
    Einsums_Config
    Einsums_Errors
    Einsums_Logging
    Einsums_Options
    Einsums_Tensor
    Einsums_TensorBase
    Einsums_Profile
  CMAKE_SUBDIRS examples tests
)
