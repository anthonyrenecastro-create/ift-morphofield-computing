from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from src.computing.runtime import Config,run
app=FastAPI(title='IFT Morphofield')
class Request(BaseModel):
    n:int=Field(12,ge=3,le=24)
    steps:int=Field(150,ge=1,le=500)
    gamma:float=Field(.5,ge=-3,le=3)
    seed:int=Field(11,ge=0,le=2147483647)
    mode:str='adaptive'
@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/')
def index(): return FileResponse(Path(__file__).resolve().parents[1]/'frontend/index.html')
@app.post('/api/run')
def execute(req:Request):
    try: return run(Config(**req.model_dump()))
    except ValueError as e: raise HTTPException(422,str(e)) from e
