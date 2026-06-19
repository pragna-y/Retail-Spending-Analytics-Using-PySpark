# -*- coding: utf-8 -*-
"""
Spending Pattern Analysis using PySpark

Description:
A PySpark-based analytics project for analyzing retail transaction data,
customer spending behavior, product demand patterns, and temporal trends.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.window import Window
import matplotlib.pyplot as plt

from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("SpendingAnalysis").getOrCreate()

df = spark.read.csv("/OnlineRetail.csv", header=True, inferSchema=True)

df.show(5)
df.printSchema()

# DATA CLEANING
# Remove null values
df = df.dropna()

# Remove negative or zero values
df = df.filter(df.Quantity > 0)
df = df.filter(df.UnitPrice > 0)

# Create Spending Column
from pyspark.sql.functions import col

df = df.withColumn("TotalAmount", col("Quantity") * col("UnitPrice"))

df.show(5)
df.printSchema()

# 1. Top Spending Customers
from pyspark.sql.functions import sum, round, col

df.groupBy("CustomerID") \
  .agg(round(sum("TotalAmount"), 2).alias("TotalSpending")) \
  .orderBy(col("TotalSpending").desc()) \
  .limit(10) \
  .show()

# 2. Product-wise Spending

from pyspark.sql.functions import col, sum, round

df.groupBy("Description") \
  .agg(round(sum("TotalAmount"), 2).alias("TotalSpending")) \
  .orderBy(col("TotalSpending").desc()) \
  .limit(10) \
  .show(truncate=30)
  #Some products generate high revenue even if they are not frequently purchased.

# 3. Month wise spending

from pyspark.sql.functions import month, try_to_timestamp, coalesce, lit, sum, round, col

# Convert 'InvoiceDate' string to timestamp and create 'InvoiceDate_ts' column
df = df.withColumn("InvoiceDate_ts", try_to_timestamp(col("InvoiceDate"), lit("dd-MM-yyyy HH:mm")))

# Extract month from 'InvoiceDate_ts' and create 'Month' column
df = df.withColumn("Month", month(col("InvoiceDate_ts")))

df_clean = df.filter(df.InvoiceDate_ts.isNotNull())

df_clean.groupBy("Month") \
  .agg(round(sum("TotalAmount"), 2).alias("TotalSpending")) \
  .orderBy("Month") \
  .show()

pdf = df.groupBy("Month") \
  .agg(round(sum("TotalAmount"), 2).alias("TotalSpending")) \
  .orderBy("Month") \
  .toPandas()

import matplotlib.pyplot as plt

plt.plot(pdf["Month"], pdf["TotalSpending"])
plt.xlabel("Month")
plt.ylabel("Total Spending")
plt.title("Monthly Spending Trend")
plt.show()

# 4. Most Purchased Products

from pyspark.sql.functions import col, substring

df.groupBy("Description") \
  .count() \
  .orderBy(col("count").desc()) \
  .limit(10) \
  .withColumn("ShortDescription", substring("Description", 1, 30)) \
  .select("ShortDescription", "count") \
  .withColumnRenamed("count", "PurchaseCount") \
  .show(truncate=False)

# 5. Country-wise Spending

from pyspark.sql.functions import sum, round, col

df.groupBy("Country") \
  .agg(round(sum("TotalAmount"), 2).alias("TotalSpending")) \
  .orderBy(col("TotalSpending").desc()) \
  .show()

# Country-wise Spending
pdf = df.groupBy("Country").sum("TotalAmount").toPandas()

import matplotlib.pyplot as plt

pdf.plot(kind='bar', x='Country', y='sum(TotalAmount)')
plt.show()

# 6. Average Spending Per Customer
from pyspark.sql.functions import avg, round

df.groupBy("CustomerID") \
  .agg(round(avg("TotalAmount"), 2).alias("AvgSpending")) \
  .show()

monthly = df.groupBy("Month") \
            .agg(sum("TotalAmount").alias("TotalSpend")) \
            .orderBy("Month")

from pyspark.sql.window import Window
from pyspark.sql.functions import avg

windowSpec = Window.orderBy("Month").rowsBetween(-3, 0)

monthly = monthly.withColumn("MovingAvg",
                             avg("TotalSpend").over(windowSpec))

monthly.show()

monthly_pd = monthly.toPandas()

# Remove first few rows where moving average is unstable
monthly_pd = monthly_pd[monthly_pd["Month"] >= 4].reset_index(drop=True)

# 7. high spending periods using moving averages

import matplotlib.pyplot as plt

plt.figure()

# Actual Spending
plt.plot(monthly_pd["Month"], monthly_pd["TotalSpend"],
         marker='o', label="Actual Spending")

# Moving Average
plt.plot(monthly_pd["Month"], monthly_pd["MovingAvg"],
         linestyle='--', label="Moving Average")

# Highlight peaks
for i in range(len(monthly_pd)):
    if monthly_pd["TotalSpend"][i] > monthly_pd["MovingAvg"][i]:
        plt.scatter(monthly_pd["Month"][i],
                    monthly_pd["TotalSpend"][i])

plt.title("Spending Forecast with Highlighted Peak Periods")
plt.xlabel("Month")
plt.ylabel("Total Spending")
plt.legend()
plt.grid()

plt.show()

clean_scatter = df.filter((df["Quantity"] < 2000) & (df["TotalAmount"] < 20000))

scatter_pd = clean_scatter.select("Quantity", "TotalAmount") \
                          .sample(fraction=0.2) \
                          .toPandas()

# 8. Spending vs Quantity Scatter

scatter_df = df.select("Quantity", "TotalAmount").dropna()

# Sample data (important for performance)
scatter_pd = scatter_df.sample(fraction=0.1).toPandas()

# Plot
import matplotlib.pyplot as plt

plt.figure()

plt.scatter(scatter_pd["Quantity"], scatter_pd["TotalAmount"])

plt.title("Spending vs Quantity")
plt.xlabel("Quantity")
plt.ylabel("Total Spending")

plt.grid()
plt.show()

spark.stop()
