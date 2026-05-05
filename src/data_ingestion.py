import numpy as np
import pandas as pd 
from sklearn.model_selection import train_test_split
import os 

# Step 1 : Load Dataset
df = pd.read_csv("https://raw.githubusercontent.com/Giohanny/Twitter-Sentiment-Analysis/refs/heads/master/text_emotion.csv")

# Step  2 : Drop columns which are irrelavent
df.drop(columns=["tweet_id","author"], inplace=True)

# step 3 : we only have happiness and sadness label data
final_df = df[df['sentiment'].isin(["sadness","happiness"])]

# step 4 :  give happiness = 1 and sadness = 0
final_df['sentiment'] = final_df['sentiment'].replace({'happiness': 1, 'sadness': 0})

# step 5 : split train and test
train_data,test_data = train_test_split(final_df,test_size=0.20,random_state=42)

# step 6 : create new directory 
data_path = os.path.join("data","raw")
os.makedirs(data_path) # we create a folder named data inside this also create raw folder

# step 7 : save train and test data in raw folder in .csv formate
train_data.to_csv(os.path.join(data_path,"train.csv"))
test_data.to_csv(os.path.join(data_path,"test.csv"))
