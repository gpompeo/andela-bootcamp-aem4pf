from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    SparseVectorParams, SparseVector,
    Prefetch, FusionQuery, Fusion,
    Filter, FieldCondition, MatchValue, Range
)
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import Qdrant
from typing import List, Optional, Literal
import json
from src.config import get_settings
from src.models import Product
from src.utils.logger import setup_logger

# Setup logger for vector store operations
logger = setup_logger(__name__)


class VectorStoreManager:
    """Manages Qdrant vector store with hybrid search (dense + sparse BM25)

    Features:
    - Dense semantic search via OpenAI embeddings (1536 dims)
    - Sparse BM25 search via fastembed for keyword matching
    - Reciprocal Rank Fusion (RRF) for combining results
    - Category/subcategory/genre filtering (pre-retrieval)
    - Price range filtering and sorting (post-retrieval)
    - Similarity score exposure for agent context
    """

    def __init__(self):
        self.settings = get_settings()

        # Local Qdrant client with persistence
        self.client = QdrantClient(path=self.settings.qdrant_path)

        # Dense embeddings (OpenAI)
        self.embeddings = OpenAIEmbeddings(
            model=self.settings.embedding_model,
            api_key=self.settings.openai_api_key
        )

        # Sparse embeddings (BM25) - graceful degradation if unavailable
        self.sparse_encoder = None
        self.sparse_available = False
        try:
            from fastembed import SparseTextEmbedding
            self.sparse_encoder = SparseTextEmbedding(
                model_name=self.settings.sparse_model
            )
            self.sparse_available = True
        except Exception as e:
            logger.warning(f"Sparse model unavailable: {e}. Falling back to dense-only search")

    def collection_exists(self) -> bool:
        """Check if collection exists in Qdrant"""
        try:
            collections = self.client.get_collections().collections
            return any(c.name == self.settings.collection_name for c in collections)
        except Exception:
            return False

    def initialize_collection(self, force_recreate: bool = False):
        """Create Qdrant collection with hybrid search support

        Creates named vectors:
        - 'dense': COSINE similarity (1536 dims from OpenAI)
        - 'sparse': BM25 sparse vectors (variable dims)

        Args:
            force_recreate: Delete and recreate if exists
        """
        if self.collection_exists() and not force_recreate:
            logger.info(f"Collection '{self.settings.collection_name}' exists. Skipping creation. Use force_recreate=True to rebuild.")
            return

        # Named vectors configuration
        vectors_config = {
            "dense": VectorParams(
                size=self.settings.vector_size,
                distance=Distance.COSINE
            )
        }

        # Add sparse vector config if available
        sparse_vectors_config = None
        if self.sparse_available:
            sparse_vectors_config = {
                "sparse": SparseVectorParams()
            }

        self.client.recreate_collection(
            collection_name=self.settings.collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config
        )

        logger.info(f"Collection created: {self.settings.collection_name}")
        logger.debug(f"Dense vectors: {self.settings.vector_size} dims (COSINE)")
        if self.sparse_available:
            logger.debug(f"Sparse vectors: BM25 (keyword matching)")
            logger.debug(f"Fusion method: {self.settings.hybrid_fusion_method.upper()}")
        else:
            logger.debug("Dense-only mode (sparse vectors unavailable)")

    def load_products_from_json(self, file_path: str) -> List[Product]:
        """Load and validate products from JSON

        Args:
            file_path: Path to products.json file

        Returns:
            List of validated Product models

        Raises:
            ValidationError: If any product fails Pydantic validation
            FileNotFoundError: If file doesn't exist
        """
        with open(file_path, 'r') as f:
            products_data = json.load(f)
        return [Product(**p) for p in products_data]

    def create_product_documents(self, products: List[Product]) -> List[str]:
        """Convert products to searchable text chunks

        Creates rich text representations including all searchable fields.
        Includes subcategory and genre for better semantic matching.

        Args:
            products: List of validated Product models

        Returns:
            List of formatted document strings for embedding
        """
        documents = []
        for product in products:
            # Extract subcategory and genre from product dict
            product_dict = product.model_dump()
            subcategory = product_dict.get('subcategory')
            genre = product_dict.get('genre')

            # Build rich document
            doc = f"""Product: {product.name}
Brand: {product.brand or 'N/A'}
Category: {product.category}"""

            if subcategory:
                doc += f"\nSubcategory: {subcategory}"
            if genre:
                doc += f"\nGenre: {genre}"

            doc += f"""
Price: ${product.price}
Description: {product.description}
Stock Status: {product.stock_status} ({product.inventory_quantity} units available)
Product ID: {product.id}"""

            documents.append(doc)
        return documents

    def index_products(self, products: List[Product]):
        """Embed and index products with hybrid vectors (dense + sparse)

        Generates both dense (OpenAI) and sparse (BM25) embeddings.
        Includes subcategory and genre in payload for filtering.

        Args:
            products: List of validated Product models
        """
        documents = self.create_product_documents(products)

        # Generate dense embeddings
        logger.debug("Generating dense embeddings...")
        dense_embeddings = [self.embeddings.embed_query(doc) for doc in documents]

        # Generate sparse embeddings if available
        sparse_embeddings = []
        if self.sparse_available:
            logger.debug("Generating sparse embeddings (BM25)...")
            try:
                sparse_results = list(self.sparse_encoder.embed(documents))
                for sparse_result in sparse_results:
                    sparse_embeddings.append({
                        'indices': sparse_result.indices.tolist(),
                        'values': sparse_result.values.tolist()
                    })
            except Exception as e:
                logger.warning(f"Sparse embedding failed: {e}. Indexing with dense vectors only")
                self.sparse_available = False

        # Create points with hybrid vectors
        points = []
        for idx, (product, doc, dense_vec) in enumerate(zip(products, documents, dense_embeddings)):
            # Extract subcategory/genre from product dict
            product_dict = product.model_dump()

            # Build named vectors
            vectors = {"dense": dense_vec}
            if self.sparse_available and idx < len(sparse_embeddings):
                vectors["sparse"] = SparseVector(
                    indices=sparse_embeddings[idx]['indices'],
                    values=sparse_embeddings[idx]['values']
                )

            point = PointStruct(
                id=idx,
                vector=vectors,
                payload={
                    "product_id": product.id,
                    "name": product.name,
                    "price": product.price,
                    "category": product.category,
                    "subcategory": product_dict.get('subcategory'),
                    "genre": product_dict.get('genre'),
                    "stock_status": product.stock_status,
                    "inventory_quantity": product.inventory_quantity,
                    "description": product.description,
                    "brand": product.brand,
                    "text": doc
                }
            )
            points.append(point)

        self.client.upsert(
            collection_name=self.settings.collection_name,
            points=points
        )

        logger.info(f"Indexed {len(points)} products")
        if self.sparse_available:
            logger.debug("Hybrid mode: dense + sparse vectors")
        else:
            logger.debug("Dense-only mode")

    def search_products(
        self,
        query: str,
        k: int = 5,
        category: Optional[str] = None,
        subcategory: Optional[str] = None,
        genre: Optional[str] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        sort_by_price: Optional[Literal['asc', 'desc']] = None,
        include_scores: bool = False
    ) -> List[dict]:
        """Hybrid search with comprehensive filtering and sorting

        Search pipeline:
        1. Category/subcategory/genre pre-filtering (Qdrant server-side)
        2. Hybrid search (dense + sparse with RRF fusion)
        3. Price range post-filtering
        4. Price sorting (if requested)
        5. Limit to k results

        Args:
            query: Search query string
            k: Number of results to return (default: 5)
            category: Filter by category (electronics, clothing, etc.)
            subcategory: Filter by subcategory (laptop, smartphone, etc.)
            genre: Filter by genre (for books: Science Fiction, Fantasy, etc.)
            min_price: Minimum price threshold
            max_price: Maximum price threshold
            sort_by_price: Sort by price ('asc' or 'desc', default: relevance)
            include_scores: Include similarity scores in results (for agent)

        Returns:
            List of product payloads ranked by relevance/price
        """
        # Calculate internal retrieval limit (retrieve more for filtering)
        k_internal = k * self.settings.hybrid_retrieval_multiplier

        # Build category/subcategory/genre filter (pre-retrieval)
        filter_conditions = []
        if category:
            filter_conditions.append(
                FieldCondition(key="category", match=MatchValue(value=category))
            )
        if subcategory:
            filter_conditions.append(
                FieldCondition(key="subcategory", match=MatchValue(value=subcategory))
            )
        if genre:
            filter_conditions.append(
                FieldCondition(key="genre", match=MatchValue(value=genre))
            )

        pre_filter = Filter(must=filter_conditions) if filter_conditions else None

        # Generate embeddings
        dense_vector = self.embeddings.embed_query(query)

        # Execute hybrid search if sparse available, otherwise dense-only
        if self.sparse_available:
            try:
                # Generate sparse vector
                sparse_result = list(self.sparse_encoder.embed([query]))[0]
                sparse_vector = SparseVector(
                    indices=sparse_result.indices.tolist(),
                    values=sparse_result.values.tolist()
                )

                # Hybrid query with RRF fusion
                results = self.client.query_points(
                    collection_name=self.settings.collection_name,
                    prefetch=[
                        Prefetch(
                            query=dense_vector,
                            using="dense",
                            limit=k_internal,
                            filter=pre_filter
                        ),
                        Prefetch(
                            query=sparse_vector,
                            using="sparse",
                            limit=k_internal,
                            filter=pre_filter
                        )
                    ],
                    query=FusionQuery(fusion=Fusion.RRF),
                    limit=k_internal,
                    with_payload=True
                ).points
            except Exception as e:
                logger.warning(f"Hybrid search failed: {e}, falling back to dense-only")
                results = self._dense_search(dense_vector, k_internal, pre_filter)
        else:
            # Dense-only search
            results = self._dense_search(dense_vector, k_internal, pre_filter)

        # Post-processing: price range filtering
        if min_price is not None or max_price is not None:
            results = [
                r for r in results
                if (min_price is None or r.payload['price'] >= min_price)
                and (max_price is None or r.payload['price'] <= max_price)
            ]

        # Priority 1: Sorting by price (overrides relevance ranking)
        if sort_by_price:
            results = sorted(
                results,
                key=lambda x: x.payload['price'],
                reverse=(sort_by_price == 'desc')
            )

        # Limit to k results
        results = results[:k]

        # Format output
        output = []
        for hit in results:
            product = hit.payload.copy()
            if include_scores:
                product['_score'] = hit.score
            output.append(product)

        return output

    def _dense_search(self, query_vector: List[float], limit: int, filter: Optional[Filter]) -> List:
        """Fallback dense-only search

        Used when sparse vectors are unavailable or hybrid search fails.
        """
        return self.client.query_points(
            collection_name=self.settings.collection_name,
            query=query_vector,
            using="dense",
            limit=limit,
            query_filter=filter,
            with_payload=True
        ).points

    def get_langchain_vectorstore(self) -> Qdrant:
        """Return LangChain Qdrant wrapper for retrieval

        Returns Qdrant instance configured for dense vectors only.
        Used by LangChain retrieval chains if needed.

        Returns:
            Qdrant instance configured with existing collection
        """
        return Qdrant(
            client=self.client,
            collection_name=self.settings.collection_name,
            embeddings=self.embeddings,
            vector_name="dense"  # Specify dense vector for LangChain
        )
