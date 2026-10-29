import os
from pinecone import Pinecone
idx = Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index("medical-rag-hybrid")
foreign = [i.id for page in idx.list() for i in page if not i.id.startswith("Anatomy_Gray_")]
print(len(foreign), foreign)
