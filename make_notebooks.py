import json

files = ["analysis", "preprocessing", "forecasting"]

for name in files:

    with open(name + ".py", "r", encoding="utf-8") as file:
        code = file.read()

    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# " + name.title()]
            },
            {
                "cell_type": "code",
                "metadata": {},
                "source": code.splitlines(keepends=True),
                "execution_count": None,
                "outputs": []
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open(name + ".ipynb", "w", encoding="utf-8") as file:
        json.dump(notebook, file, indent=4)

    print(name + ".ipynb created successfully")