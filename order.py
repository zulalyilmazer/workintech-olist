import pandas as pd
import numpy as np
from olist.utils import haversine_distance
from olist.data import Olist


class Order:

    def __init__(self):
        self.data = Olist().get_data()

    def get_wait_time(self, is_delivered=True):

        orders = self.data["orders"].copy()

        if is_delivered:
            orders = orders[
                orders["order_status"] == "delivered"
            ].copy()

        date_columns = [
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date"
        ]

        orders[date_columns] = orders[date_columns].apply(pd.to_datetime)

        orders["wait_time"] = (
            orders["order_delivered_customer_date"]
            - orders["order_purchase_timestamp"]
        ) / np.timedelta64(1, "D")

        orders["expected_wait_time"] = (
            orders["order_estimated_delivery_date"]
            - orders["order_purchase_timestamp"]
        ) / np.timedelta64(1, "D")

        orders["delay_vs_expected"] = (
            orders["order_delivered_customer_date"]
            - orders["order_estimated_delivery_date"]
        ) / np.timedelta64(1, "D")

        orders["delay_vs_expected"] = (
            orders["delay_vs_expected"].clip(lower=0)
        )

        return orders[[
            "order_id",
            "wait_time",
            "expected_wait_time",
            "delay_vs_expected",
            "order_status"
        ]]

    def get_review_score(self):

        reviews = self.data["order_reviews"].copy()

        reviews["dim_is_five_star"] = (
            reviews["review_score"] == 5
        ).astype(int)

        reviews["dim_is_one_star"] = (
            reviews["review_score"] == 1
        ).astype(int)

        return reviews[[
            "order_id",
            "dim_is_five_star",
            "dim_is_one_star",
            "review_score"
        ]]

    def get_number_items(self):

        order_items = self.data["order_items"].copy()

        return (
            order_items
            .groupby("order_id")["product_id"]
            .count()
            .reset_index()
            .rename(columns={"product_id": "number_of_items"})
        )

    def get_number_sellers(self):

        order_items = self.data["order_items"].copy()

        return (
            order_items
            .groupby("order_id")["seller_id"]
            .nunique()
            .reset_index()
            .rename(columns={"seller_id": "number_of_sellers"})
        )

    def get_price_and_freight(self):

        order_items = self.data["order_items"].copy()

        return (
            order_items
            .groupby("order_id")[["price", "freight_value"]]
            .sum()
            .reset_index()
        )

    def get_distance_seller_customer(self):
        pass

    def get_training_data(
        self,
        is_delivered=True,
        with_distance_seller_customer=False
    ):

        training_data = self.get_wait_time(is_delivered)

        training_data = training_data.merge(
            self.get_review_score(),
            on="order_id",
            how="left"
        )

        training_data = training_data.merge(
            self.get_number_items(),
            on="order_id",
            how="left"
        )

        training_data = training_data.merge(
            self.get_number_sellers(),
            on="order_id",
            how="left"
        )

        training_data = training_data.merge(
            self.get_price_and_freight(),
            on="order_id",
            how="left"
        )

        if with_distance_seller_customer:
            training_data = training_data.merge(
                self.get_distance_seller_customer(),
                on="order_id",
                how="left"
            )

        return training_data.dropna()
