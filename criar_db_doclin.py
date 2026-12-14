"""
CRIAÇÃO DO BANCO CHROMA COM DOCLING

O Docling:
- interpreta a estrutura dos PDFs;
- preserva melhor títulos, tabelas e ordem de leitura;
- cria chunks contextualizados;
- executa localmente.

O banco criado permanece compatível com o app.py.
"""

from pathlib import Path
#from langchain_community.vectorstores.utils import filter_complex_metadata
from docling.chunking import HybridChunker
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from docling_pictures import chunking_serializer_provider


# ============================================================
# CONFIGURAÇÕES
# ============================================================

PASTA_BASE = Path("base")

# Use um nome diferente inicialmente para preservar o banco antigo.
PASTA_BANCO = Path("db_docling")

NOME_COLECAO = "documentos_pdf"

MODELO_EMBEDDING = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# Texto dentro de figuras (linhas do tempo, diagramas, infográficos).
# O Docling extrai esse texto, mas por padrão o descarta nos chunks.
#   "include":     inclui o texto da figura, sem as linhas que são só números,
#                  datas ou marcações de eixo de gráficos (recomendado)
#   "include_all": inclui todo o texto da figura
#   "skip":        comportamento padrão do Docling (só "<!-- image -->")
# Ao mudar este valor, recrie o banco: os chunks e seus ids mudam.
TEXTO_EM_FIGURAS = "include"


# ============================================================
# LOCALIZAR OS PDFs
# ============================================================

def localizar_pdfs():
    """
    Localiza todos os arquivos PDF da pasta base.
    """

    if not PASTA_BASE.exists():
        raise FileNotFoundError(
            f"A pasta não foi encontrada: {PASTA_BASE.resolve()}"
        )

    arquivos_pdf = sorted(PASTA_BASE.glob("*.pdf"))

    if not arquivos_pdf:
        raise FileNotFoundError(
            f"Nenhum PDF foi encontrado em: {PASTA_BASE.resolve()}"
        )

    print(f"\n[LOG] PDFs encontrados: {len(arquivos_pdf)}")

    for arquivo in arquivos_pdf:
        print(f"      - {arquivo.name}")

    return arquivos_pdf


# ============================================================
# CARREGAR E DIVIDIR COM DOCLING
# ============================================================

def carregar_chunks_docling(arquivos_pdf):
    """
    Converte e divide os PDFs usando a estrutura identificada
    pelo Docling.
    """

    print("\n[LOG] Iniciando processamento com Docling...")

    caminhos = [
        str(arquivo.resolve())
        for arquivo in arquivos_pdf
    ]

    chunker = HybridChunker(
        tokenizer=MODELO_EMBEDDING,
        merge_peers=True,
        serializer_provider=chunking_serializer_provider(TEXTO_EM_FIGURAS),
    )

    carregador = DoclingLoader(
        file_path=caminhos,
        export_type=ExportType.DOC_CHUNKS,
        chunker=chunker
    )

    chunks = carregador.load()

    if not chunks:
        raise ValueError(
            "O Docling não conseguiu gerar chunks dos PDFs."
        )

    # Acrescenta informações úteis aos metadados.
    for numero, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = numero
        chunk.metadata["modelo_embedding"] = MODELO_EMBEDDING
        chunk.metadata["processador"] = "docling"

    print(f"[LOG] Total de chunks criados: {len(chunks)}")

    return chunks


# ============================================================
# CARREGAR EMBEDDINGS
# ============================================================

def carregar_embeddings():
    """
    Carrega o mesmo modelo usado pelo app.py.
    """

    print("\n[LOG] Carregando o modelo de embeddings...")
    print(f"[LOG] Modelo: {MODELO_EMBEDDING}")

    embeddings = HuggingFaceEmbeddings(
        model_name=MODELO_EMBEDDING,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32
        }
    )

    print("[OK] Modelo de embeddings carregado.")

    return embeddings
##############################################################
# Preparar Metadados
##############################################################
def preparar_metadados_para_chroma(chunks):
    """
    Converte os metadados complexos do Docling em valores
    simples aceitos pelo ChromaDB.
    """

    chunks_limpos = []

    for numero, chunk in enumerate(chunks, start=1):
        metadata_original = chunk.metadata or {}
        dl_meta = metadata_original.get("dl_meta", {})

        nome_arquivo = "Fonte não identificada"
        paginas = []

        if isinstance(dl_meta, dict):
            origem = dl_meta.get("origin", {})

            if isinstance(origem, dict):
                nome_arquivo = origem.get(
                    "filename",
                    nome_arquivo
                )

            itens = dl_meta.get("doc_items", [])

            if isinstance(itens, list):
                for item in itens:
                    if not isinstance(item, dict):
                        continue

                    proveniencias = item.get("prov", [])

                    if not isinstance(proveniencias, list):
                        continue

                    for proveniencia in proveniencias:
                        if not isinstance(proveniencia, dict):
                            continue

                        pagina = proveniencia.get("page_no")

                        if pagina is not None:
                            try:
                                paginas.append(int(pagina))
                            except (TypeError, ValueError):
                                pass

        paginas = sorted(set(paginas))

        # Substitui completamente o metadata complexo.
        metadata_limpo = {
            "source": str(nome_arquivo),
            "chunk_id": int(numero),
            "processador": "docling",
            "modelo_embedding": str(MODELO_EMBEDDING)
        }

        if paginas:
            # O app.py adiciona 1 ao valor armazenado.
            metadata_limpo["page"] = int(paginas[0] - 1)
            metadata_limpo["paginas"] = ", ".join(
                str(pagina) for pagina in paginas
            )

        chunk.metadata = metadata_limpo
        chunks_limpos.append(chunk)

    print(
        f"[LOG] Metadados de {len(chunks_limpos)} "
        "chunks preparados para o Chroma."
    )

    return chunks_limpos
# ============================================================
# CRIAR O BANCO
# ============================================================

def criar_banco(chunks, embeddings):
    """
    Vetoriza os chunks e cria o banco Chroma.
    """

    if PASTA_BANCO.exists():
        raise FileExistsError(
            f"O banco já existe em: {PASTA_BANCO.resolve()}\n"
            "Renomeie ou remova essa pasta antes de executar novamente."
        )

    print("\n[LOG] Criando banco vetorial...")

    banco = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(PASTA_BANCO),
        collection_name=NOME_COLECAO
    )

    quantidade = banco._collection.count()

    print("\n[OK] Banco vetorial criado.")
    print(f"[OK] Local: {PASTA_BANCO.resolve()}")
    print(f"[OK] Coleção: {NOME_COLECAO}")
    print(f"[OK] Registros armazenados: {quantidade}")


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

def criar_db():
    print("=" * 65)
    print("CRIAÇÃO DO BANCO VETORIAL COM DOCLING")
    print("=" * 65)

    try:
        arquivos_pdf = localizar_pdfs()

        chunks = carregar_chunks_docling(
            arquivos_pdf=arquivos_pdf
        )

        chunks = preparar_metadados_para_chroma(
            chunks=chunks
        )

        embeddings = carregar_embeddings()

        criar_banco(
            chunks=chunks,
            embeddings=embeddings
        )

    except Exception as erro:
        print("\n[ERRO] Não foi possível criar o banco.")
        print(f"[ERRO] {type(erro).__name__}: {erro}")
        raise


if __name__ == "__main__":
    criar_db()