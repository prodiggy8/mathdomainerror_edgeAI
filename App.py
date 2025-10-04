from dotenv import load_dotenv
import os

if os.getenv('env') == None:
    load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers.model import router_model
from sys import stdout
import uvicorn
import logging
from core.Drone import scheduler
from contextlib import asynccontextmanager

origins = [
    'http://127.0.0.1:8080/',
    '*'
]

@asynccontextmanager
async def lifespan(app: FastAPI):
    scheduler.start()
    yield
    scheduler.shutdown()

app = FastAPI()
app.include_router(router_model)
app.add_middleware(
    CORSMiddleware,
    allow_origins = origins,
    allow_credentials = True,
    allow_methods = ['*'],
    allow_headers = ['*']
)

@app.get('/metrics')
def metrics():
    return {'message': 'Live'}

if __name__ == '__main__':
    logging.basicConfig(stream = stdout, level = logging.ERROR,
                        format = '%(asctime)s %(name)s %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    uvicorn.run('App:app', port = 8000, host = '0.0.0.0')