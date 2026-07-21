from pathlib import Path
import pandas as pd


class Olist:
    """
    The Olist class provides methods to interact with Olist's e-commerce data.

    Methods:
        get_data():
            Loads and returns a dictionary where keys are dataset names (e.g., 'sellers', 'orders')
            and values are pandas DataFrames loaded from corresponding CSV files.

        ping():
            Prints "pong" to confirm the method is callable.
    """

    def get_data(self):
        """
        This function returns a Python dict.
        Its keys should be 'sellers', 'orders', 'order_items' etc...
        Its values should be pandas.DataFrames loaded from csv files
        """

        csv_path = Path.home() / ".workintech" / "olist" / "data" / "csv"

        file_paths = [
            path
            for path in csv_path.iterdir()
            if path.is_file() and path.suffix == ".csv"
        ]

        file_names = [path.name for path in file_paths]

        key_names = [
            file_name
            .replace("olist_", "")
            .replace("_dataset.csv", "")
            .replace(".csv", "")
            for file_name in file_names
        ]

        data = {
            key: pd.read_csv(path)
            for key, path in zip(key_names, file_paths)
        }

        return data

    def ping(self):
        """
        You call ping I print pong.
        """
        print("pong")
