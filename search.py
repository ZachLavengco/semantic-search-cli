import os
from pathlib import Path
import faiss
import numpy as np
from langchain_openai import OpenAIEmbeddings

def embed_lines(lines):
    emb = OpenAIEmbeddings()
    vecs = np.array(emb.embed_documents(lines)).astype('float32')
    index = faiss.IndexFlatIP(vecs.shape[1])
    faiss.normalize_L2(vecs)
    index.add(vecs)
    return index, lines, vecs

def main():
    path = Path(os.environ.get('CORPUS', 'corpus.txt'))
    lines = [l.strip() for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    index, lines, vecs = embed_lines(lines)
    q = os.environ.get('Q', 'database indexing')
    emb = OpenAIEmbeddings()
    qv = np.array([emb.embed_query(q)]).astype('float32')
    faiss.normalize_L2(qv)
    D, I = index.search(qv, 3)
    for rank, idx in enumerate(I[0]):
        print(rank, D[0][rank], lines[idx])

if __name__ == '__main__':
    main()
