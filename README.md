# Customer Churn Prediction Web App

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Bootstrap](https://img.shields.io/badge/Bootstrap-UI-7952B3?style=for-the-badge&logo=bootstrap&logoColor=white)

A Flask-based machine learning web application that predicts whether a telecom customer is likely to churn based on customer demographics, account details, and service usage. The application uses a trained **Random Forest Classifier** to provide churn predictions along with a confidence score.

---

## Features

- 📊 Predict customer churn using Machine Learning
- 🌲 Random Forest Classifier
- ⚙️ Automated data preprocessing & feature engineering
- ✅ Input validation for user-friendly experience
- 📈 Displays prediction confidence score
- 💻 Responsive web interface built with Flask & Bootstrap

---

## Tech Stack

- **Backend:** Flask
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas
- **Frontend:** HTML, CSS, Bootstrap
- **Language:** Python

---

## Project Structure

```text
customer-churn-prediction/
│── app.py
│── model.sav
│── templates/
│   └── home.html
│── datasets/
│── notebooks/
│── screenshots/
│── README.md
```

---

## Installation

```bash
git clone <repository-url>
cd customer-churn-prediction

python -m venv venv
```

### Activate Virtual Environment

**Windows**

```bash
venv\Scripts\activate
```

**macOS/Linux**

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install flask pandas scikit-learn
```

---

## Run the Application

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000/
```

---

## How It Works

1. Enter customer information through the web form.
2. The application preprocesses the input.
3. The trained Random Forest model predicts whether the customer is likely to churn.
4. The prediction result and confidence score are displayed.

---

## Screenshots

### Home Page

![Home Page](screenshots/home.png)

### Prediction Result

![Prediction Result](screenshots/prediction.png)


---

## Future Improvements

- REST API support
- Docker deployment
- Model retraining pipeline
- User authentication
- Automated testing
- Cloud deployment (AWS/Render)

---

## License

This project is licensed under the **MIT License**.