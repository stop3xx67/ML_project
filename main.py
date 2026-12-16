from fastapi import FastAPI


app = FastAPI()


@app.get("/")
def first_task():
    return {"message": "ml churn service is running"}