
import sys

import pandas as pd
import numpy as np
import sklearn
import streamlit as st


def check_environment():
    print("=" * 45)
    print("HOUSE PRICE PREDICTION SYSTEM")
    print("=" * 45)

    print(f"Python Version : {sys.version.split()[0]}")
    print(f"Pandas Version : {pd.__version__}")
    print(f"NumPy Version  : {np.__version__}")
    print(f"Scikit-learn   : {sklearn.__version__}")
    print(f"Streamlit      : {st.__version__}")

    print("=" * 45)
    print("Environment verification successful!")
    print("=" * 45)


if __name__ == "__main__":
    check_environment()
