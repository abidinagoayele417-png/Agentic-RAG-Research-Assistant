
from importlib.metadata import version, PackageNotFoundError
import importlib

# Required packages and their import modules
packages = {
    "llama-index-core": "llama_index.core",
    "llama-index-llms-openai": "llama_index.llms.openai",
    "llama-index-embeddings-huggingface": "llama_index.embeddings.huggingface",
    "llama-index-vector-stores-chroma": "llama_index.vector_stores.chroma",
    "llama-index-readers-file": "llama_index.readers.file",
    "sentence-transformers": "sentence_transformers",
    "chromadb": "chromadb",
    "openai": "openai",
    "pypdf": "pypdf",
    "python-dotenv": "dotenv",
    "ipykernel": "ipykernel",
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "scikit-learn": "sklearn",
}

print("=" * 55)
print("RESEARCH ASSISTANT RAG - LIBRARY VERIFICATION")
print("=" * 55)

passed = 0
failed = 0

for package, module in packages.items():
    try:
        importlib.import_module(module)
        try:
            installed_version = version(package)
        except PackageNotFoundError:
            installed_version = "Version unavailable"

        print(f"[OK]      {package}: {installed_version}")
        passed += 1

    except Exception as error:
        print(f"[FAILED]  {package}: {type(error).__name__}: {error}")
        failed += 1

print("\n" + "=" * 55)
print(f"PASSED: {passed}")
print(f"FAILED: {failed}")
print("=" * 55)

if failed == 0:
    print("ALL LIBRARY CHECKS PASSED!")
else:
    print("Some libraries need attention.")
