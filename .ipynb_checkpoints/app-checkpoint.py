import gradio as gr
import pandas as pd
import numpy as np
import joblib
import os


# Load saved files
segmentation_pipeline = joblib.load("segmentation_pipeline.pkl")
kmeans_model = joblib.load("kmeans_model.pkl")
churn_model = joblib.load("churn_pipeline_rf.pkl")

if os.path.exists("segment_name_map.pkl"):
    segment_name_map = joblib.load("segment_name_map.pkl")
else:
    segment_name_map = {}


# Feature lists

segmentation_features = [
    'Recency', 'Frequency', 'Monetary', 'Avg_Order_Value',
    'Total_Quantity', 'Customer_Tenure', 'Purchase_Span',
    'Avg_Days_Between_Purchases', 'Return_Rate', 'CLV'
]

#Churn features (8 features only)
churn_features = [
    'Monetary',
    'Avg_Order_Value',
    'Total_Quantity',
    'Customer_Tenure',
    'Purchase_Span',
    'Avg_Days_Between_Purchases',
    'Return_Count',
    'Return_Quantity'
]


# Preprocessing functions

def preprocess_segmentation(values):
    df = pd.DataFrame([values], columns=segmentation_features)

    # same log transform used in training
    for col in ['Frequency', 'Monetary', 'Avg_Order_Value', 'Total_Quantity', 'CLV']:
        df[col] = np.log1p(df[col])

    scaled = segmentation_pipeline.transform(df)
    return scaled

def preprocess_churn(values):
    df = pd.DataFrame([values], columns=churn_features)

   
    for col in ['Monetary', 'Avg_Order_Value', 'Total_Quantity']:
        df[col] = np.log1p(df[col])

    return df


# Segment Prediction

def predict_segment(
    recency, frequency, monetary, avg_order_value,
    total_quantity, customer_tenure, purchase_span,
    avg_days_between_purchases, return_rate, clv
):
    try:
        values = [
            recency, frequency, monetary, avg_order_value,
            total_quantity, customer_tenure, purchase_span,
            avg_days_between_purchases, return_rate, clv
        ]

        scaled = preprocess_segmentation(values)
        cluster = int(kmeans_model.predict(scaled)[0])

        segment_name = segment_name_map.get(cluster, f"Segment {cluster}")

        return f"Cluster: {cluster}", f"Segment Name: {segment_name}"

    except Exception as e:
        return "Error", str(e)


# Churn Prediction

def predict_churn(
    monetary, avg_order_value, total_quantity,
    customer_tenure, purchase_span, avg_days_between_purchases,
    return_count, return_quantity
):
    try:
        values = [
            monetary, avg_order_value, total_quantity,
            customer_tenure, purchase_span, avg_days_between_purchases,
            return_count, return_quantity
        ]

        df = preprocess_churn(values)

        pred = int(churn_model.predict(df)[0])
        prob = float(churn_model.predict_proba(df)[0][1])

        churn_status = "Churn Likely" if pred == 1 else "Not Likely to Churn"

        if prob >= 0.75:
            risk = "High Risk"
        elif prob >= 0.40:
            risk = "Medium Risk"
        else:
            risk = "Low Risk"

        return churn_status, f"{prob:.2%}", risk

    except Exception as e:
        return "Error", "Error", str(e)


# Gradio UI 

with gr.Blocks(theme=gr.themes.Soft(), title="E-commerce Customer Insights App") as demo:
    gr.Markdown("""
    #  E-commerce Customer Insights App
    ### Customer Segmentation & Churn Prediction
    This app helps identify customer segments and estimate churn risk using purchase behavior.
    """)

    
    # Tab 1: Segmentation
    
    with gr.Tab("Customer Segmentation"):
        gr.Markdown("""
        ##  Predict Customer Segment
        Use customer purchase details to classify the customer into a business-friendly segment.
        """)

        with gr.Accordion("🧾 Basic Purchase Metrics", open=True):
            with gr.Row():
                recency = gr.Number(label="Days Since Last Purchase (Recency)", value=30)
                frequency = gr.Number(label="Number of Orders (Frequency)", value=5)

            with gr.Row():
                monetary = gr.Number(label="Total Spend (Monetary)", value=1000)
                avg_order_value = gr.Number(label="Average Spend per Order", value=200)

            with gr.Row():
                total_quantity = gr.Number(label="Total Items Purchased", value=50)
                clv = gr.Number(label="Estimated Customer Lifetime Value (CLV)", value=1200)

        with gr.Accordion("📈 Customer Behavior Metrics", open=False):
            with gr.Row():
                customer_tenure = gr.Number(label="Customer Relationship Duration (days)", value=180)
                purchase_span = gr.Number(label="Active Purchase Period (days)", value=150)

            with gr.Row():
                avg_days_between_purchases = gr.Number(label="Average Gap Between Orders (days)", value=20)
                return_rate = gr.Number(label="Return Rate (0 to 1)", value=0.10)

        gr.Markdown("""
        **Quick meanings:**  
        - **Recency** = how recently the customer purchased  
        - **Frequency** = how often the customer purchases  
        - **Monetary** = how much the customer spends  
        - **CLV** = estimated long-term customer value  
        """)

        seg_btn = gr.Button("🔍 Predict Segment", variant="primary")

        with gr.Row():
            seg_out1 = gr.Textbox(label="Cluster ID")
            seg_out2 = gr.Textbox(label="Customer Segment")

        seg_btn.click(
            fn=predict_segment,
            inputs=[
                recency, frequency, monetary, avg_order_value,
                total_quantity, customer_tenure, purchase_span,
                avg_days_between_purchases, return_rate, clv
            ],
            outputs=[seg_out1, seg_out2]
        )

    
    # Tab 2: Churn
    
    with gr.Tab("Churn Prediction"):
        gr.Markdown("""
        ##  Predict Customer Churn Risk
        Use customer purchase and return behavior to estimate whether the customer is likely to stop purchasing.
        """)

        with gr.Accordion(" Basic Purchase Metrics", open=True):
            with gr.Row():
                c_monetary = gr.Number(label="Total Spend (Monetary)", value=1000)
                c_avg_order_value = gr.Number(label="Average Spend per Order", value=200)

            with gr.Row():
                c_total_quantity = gr.Number(label="Total Items Purchased", value=50)

        with gr.Accordion(" Customer Behavior Metrics", open=False):
            with gr.Row():
                c_customer_tenure = gr.Number(label="Customer Relationship Duration (days)", value=180)
                c_purchase_span = gr.Number(label="Active Purchase Period (days)", value=150)

            with gr.Row():
                c_avg_days_between_purchases = gr.Number(label="Average Gap Between Orders (days)", value=20)

        with gr.Accordion(" Return Behavior Metrics", open=False):
            with gr.Row():
                c_return_count = gr.Number(label="Number of Return Transactions", value=1)
                c_return_quantity = gr.Number(label="Total Returned Items", value=2)

        gr.Markdown("""
        **Quick meanings:**  
        - **Higher spending and stronger purchase activity** usually indicate healthier customers  
        - **More returns** may indicate dissatisfaction or churn risk  
        - **Long gaps between purchases** can increase churn probability  
        """)

        churn_btn = gr.Button(" Predict Churn Risk", variant="primary")

        with gr.Row():
            churn_out1 = gr.Textbox(label="Churn Status")
            churn_out2 = gr.Textbox(label="Churn Probability")
            churn_out3 = gr.Textbox(label="Risk Level")

        churn_btn.click(
            fn=predict_churn,
            inputs=[
                c_monetary, c_avg_order_value, c_total_quantity,
                c_customer_tenure, c_purchase_span, c_avg_days_between_purchases,
                c_return_count, c_return_quantity
            ],
            outputs=[churn_out1, churn_out2, churn_out3]
        )

demo.launch()