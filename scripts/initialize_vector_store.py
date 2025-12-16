#!/usr/bin/env python3
"""Initialize Qdrant vector store with product data

Run this script once to:
1. Create Qdrant collection
2. Load products from data/products.json
3. Generate embeddings and index products
4. Test search functionality

Usage:
    python scripts/initialize_vector_store.py           # Safe mode (skip if exists)
    python scripts/initialize_vector_store.py --force   # Force recreation
"""

import sys
import argparse

from src.vector_store import VectorStoreManager


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Initialize Qdrant vector store with product data")
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force recreation of collection even if it already exists'
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Initializing Qdrant Vector Store")
    if args.force:
        print("(FORCE MODE - Will recreate collection)")
    print("=" * 60)

    try:
        # Initialize manager
        print("\n[1/4] Creating VectorStoreManager...")
        manager = VectorStoreManager()
        print(f"✓ Manager created (collection: {manager.settings.collection_name})")

        # Create collection
        print("\n[2/4] Initializing collection...")
        manager.initialize_collection(force_recreate=args.force)

        # Check if we skipped creation
        if manager.collection_exists() and not args.force:
            print(f"✓ Collection '{manager.settings.collection_name}' already exists")
            print(f"  Skipping re-indexing (use --force to rebuild)")

            # Skip to testing
            print("\n" + "=" * 60)
            print("Testing Search Functionality")
            print("=" * 60)

            # Quick test queries
            test_queries = [
                ("laptop", {"k": 3}),
                ("smartphone", {"max_price": 1000.0, "k": 3}),
            ]

            for query, params in test_queries:
                print(f"\n→ Query: '{query}' (params: {params})")
                results = manager.search_products(query, include_scores=True, **params)
                for i, result in enumerate(results, 1):
                    score = result.get('_score', 0)
                    print(f"  {i}. {result['name']} - ${result['price']} [score: {score:.3f}]")
                    print(f"     Category: {result['category']}, Stock: {result['stock_status']}")

            print("\n" + "=" * 60)
            print("✓ Vector store is ready!")
            print("=" * 60)
            print("\nNext steps:")
            print("  - Run: python src/chatbot.py")
            print("  - Or: streamlit run app/streamlit_ui.py")
            return

        print(f"✓ Collection '{manager.settings.collection_name}' created")
        print(f"  - Vector size: {manager.settings.vector_size}")
        print(f"  - Distance metric: COSINE")

        # Load products
        print("\n[3/4] Loading products from data/products.json...")
        products = manager.load_products_from_json("./data/products.json")
        print(f"✓ Loaded {len(products)} products")

        # Validate product distribution
        categories = {}
        stock_status = {}
        for product in products:
            categories[product.category] = categories.get(product.category, 0) + 1
            stock_status[product.stock_status] = stock_status.get(product.stock_status, 0) + 1

        print("\n  Category distribution:")
        for cat, count in sorted(categories.items()):
            print(f"    - {cat}: {count} products")

        print("\n  Stock status distribution:")
        for status, count in sorted(stock_status.items()):
            print(f"    - {status}: {count} products")

        # Index products
        print("\n[4/4] Generating embeddings and indexing products...")
        print("  (This may take 30-60 seconds depending on API speed)")
        manager.index_products(products)
        print(f"✓ Indexed {len(products)} products successfully")

        # Test search
        print("\n" + "=" * 60)
        print("Testing Search Functionality")
        print("=" * 60)

        # Test hybrid search with various features
        test_queries = [
            ("laptop", {"k": 3}, "Basic semantic search"),
            ("laptop under $1500", {"max_price": 1500.0, "sort_by_price": "asc", "k": 3}, "Price filter + sorting"),
            ("smartphone", {"subcategory": "smartphone", "min_price": 500.0, "max_price": 1000.0, "k": 3}, "Subcategory + price range"),
            ("science fiction", {"category": "books", "genre": "Science Fiction", "k": 3}, "Genre filtering"),
        ]

        for query, params, description in test_queries:
            print(f"\n→ Query: '{query}' - {description}")
            print(f"  Params: {params}")
            results = manager.search_products(query, include_scores=True, **params)
            for i, result in enumerate(results, 1):
                score = result.get('_score', 0)
                print(f"  {i}. {result['name']} - ${result['price']} [score: {score:.3f}]")
                category_path = result['category']
                if result.get('subcategory'):
                    category_path += f" > {result['subcategory']}"
                if result.get('genre'):
                    category_path += f" > {result['genre']}"
                print(f"     {category_path}, Stock: {result['stock_status']}")

        print("\n" + "=" * 60)
        print("✓ Vector store initialization complete!")
        print("=" * 60)
        print("\nNext steps:")
        print("  - Run: python src/chatbot.py")
        print("  - Or: streamlit run app/streamlit_ui.py")

    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        print("\nPlease ensure data/products.json exists.")
        print("Run product generation first if needed.")
        sys.exit(1)

    except Exception as e:
        print(f"\n✗ Error during initialization: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
