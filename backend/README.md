# NeuroPulse Backend

A clean Python backend skeleton for the NeuroPulse project.

## Requirements

- Python 3.10+

## Setup Instructions (Windows)

### 1. Create Virtual Environment

```cmd
cd backend
python -m venv venv
```

### 2. Activate Virtual Environment

```cmd
venv\Scripts\activate
```

### 3. Install Dependencies

```cmd
pip install -r requirements.txt
```

### 4. Run the Application

```cmd
python -m app.main
```

Expected output:
```
NeuroPulse backend initialized
Environment: development
Debug mode: True
```

## Project Structure

```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py
│   └── utils/
│       └── __init__.py
├── requirements.txt
└── README.md
```

## Deactivate Virtual Environment

```cmd
deactivate
```
