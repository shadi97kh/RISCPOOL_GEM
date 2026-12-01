"""Thread limits for the tests of this directory.

evalcore requires single-threaded BLAS / OpenMP pools and checks them when it
is imported. The variables are set here, before any test module is imported,
unless numpy is already loaded; in that case evalcore decides at import
whether the process can be used, and the tests are skipped if it cannot.
"""
import os
import sys

if "numpy" not in sys.modules:
    for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS"):
        os.environ[_name] = "1"
