//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Options/Declare.hpp>
#include <Einsums/TensorIO/Options.hpp>

EINSUMS_NAMESPACE_BEGIN()

int register_Einsums_TensorIO_options() {
    cl::register_option(option::IoSync);
    cl::register_option(option::IoLockTimeout);
    return 0;
}

EINSUMS_NAMESPACE_END()
