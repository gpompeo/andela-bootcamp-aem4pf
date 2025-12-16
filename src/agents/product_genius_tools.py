from typing import Annotated, Optional, Literal
from langchain_core.tools import tool
from src.vector_store import VectorStoreManager
import threading

# Global vector store manager instance (thread-safe singleton)
_vector_manager = None
_vector_manager_lock = threading.Lock()

def get_vector_manager() -> VectorStoreManager:
    """Get or create global VectorStoreManager instance (thread-safe)

    Uses double-check locking pattern to ensure thread safety
    while minimizing lock acquisition overhead.

    Returns:
        Singleton VectorStoreManager instance
    """
    global _vector_manager
    if _vector_manager is None:
        with _vector_manager_lock:
            if _vector_manager is None:
                _vector_manager = VectorStoreManager()
    return _vector_manager


@tool
def search_products(
    query: Annotated[str, "Search term for product name or description"],
    category: Annotated[Optional[str], "Filter by category (electronics, clothing, home_garden, sports, books, toys)"] = None,
    subcategory: Annotated[Optional[str], "Filter by subcategory (laptop, smartphone, etc.)"] = None,
    genre: Annotated[Optional[str], "Filter by book genre (Science Fiction, Fantasy, Thriller/Mystery, etc.)"] = None,
    min_price: Annotated[Optional[float], "Minimum price in USD"] = None,
    max_price: Annotated[Optional[float], "Maximum price in USD"] = None,
    sort_by_price: Annotated[Optional[Literal['asc', 'desc']], "Sort by price: 'asc' (low to high) or 'desc' (high to low)"] = None,
    k: Annotated[int, "Number of results to return (default: 5)"] = 5
) -> str:
    """Search for products using hybrid search (semantic + keyword matching).

    Combines dense semantic search with BM25 sparse vectors for optimal results.
    Supports comprehensive filtering and sorting capabilities.

    Features:
    - Hybrid search: semantic understanding + keyword matching
    - Category hierarchy: filter by category, subcategory, or genre
    - Price controls: range filtering (min/max) and sorting (asc/desc)
    - Configurable results: specify number of products to return

    Examples:
    - search_products("laptop") → semantic search for laptops
    - search_products("laptop", max_price=1500.0, sort_by_price="asc") → cheapest laptops under $1500
    - search_products("science fiction", category="books", genre="Science Fiction") → filtered by category and genre
    - search_products("smartphone", subcategory="smartphone", min_price=500.0, max_price=1000.0) → mid-range smartphones
    """
    manager = get_vector_manager()

    # Call hybrid search with all parameters
    results = manager.search_products(
        query=query,
        k=k,
        category=category,
        subcategory=subcategory,
        genre=genre,
        min_price=min_price,
        max_price=max_price,
        sort_by_price=sort_by_price,
        include_scores=True  # Agent sees scores, user doesn't
    )

    if not results:
        filters_desc = []
        if category:
            filters_desc.append(f"category '{category}'")
        if subcategory:
            filters_desc.append(f"subcategory '{subcategory}'")
        if genre:
            filters_desc.append(f"genre '{genre}'")
        if min_price or max_price:
            price_range = f"${min_price or 0}-${max_price or '∞'}"
            filters_desc.append(f"price range {price_range}")

        filters_str = " with " + ", ".join(filters_desc) if filters_desc else ""
        return f"No products found matching '{query}'{filters_str}"

    # Format results for LLM (include score for agent context, not shown to user)
    sort_desc = f" (sorted by price: {sort_by_price})" if sort_by_price else " (sorted by relevance)"
    output = f"Found {len(results)} product(s){sort_desc}:\n\n"

    for idx, product in enumerate(results, 1):
        score = product.get('_score', 0)
        output += f"{idx}. **{product['name']}** - ${product['price']} [relevance: {score:.3f}]\n"
        output += f"   Brand: {product.get('brand', 'N/A')}\n"

        # Build category path
        category_path = product['category']
        if product.get('subcategory'):
            category_path += f" > {product['subcategory']}"
        if product.get('genre'):
            category_path += f" > {product['genre']}"
        output += f"   Category: {category_path}\n"

        output += f"   Stock: {product['stock_status']} ({product['inventory_quantity']} units available)\n"
        output += f"   Description: {product['description'][:100]}...\n\n"

    return output


@tool
def check_inventory(
    product_name: Annotated[str, "Exact or approximate product name to check inventory for"]
) -> str:
    """Check current inventory status for a specific product.

    Returns detailed stock information including availability status, quantity,
    and price. Use this when customers ask "do you have X in stock?" or
    "how many X do you have?"
    """
    manager = get_vector_manager()
    results = manager.search_products(product_name, k=1, include_scores=True)

    if not results:
        return f"Product '{product_name}' not found in inventory. Please check the spelling or try a different search term."

    product = results[0]

    # Map stock_status to user-friendly message
    status_map = {
        "in_stock": "✓ In Stock",
        "low_stock": "⚠ Low Stock - Order Soon!",
        "out_of_stock": "✗ Out of Stock"
    }

    return f"""Inventory Status for **{product['name']}**:
- Status: {status_map.get(product['stock_status'], product['stock_status'])}
- Quantity Available: {product['inventory_quantity']} units
- Price: ${product['price']}
- Product ID: {product['product_id']}"""


@tool
def product_overview(
    product_name: Annotated[str, "Product name to get detailed overview for"]
) -> str:
    """Get comprehensive overview of a product including full description,
    specifications, pricing, brand, and availability.

    Use this for detailed product inquiries when customers want complete
    information before making a purchase decision.
    """
    manager = get_vector_manager()
    results = manager.search_products(product_name, k=1, include_scores=True)

    if not results:
        return f"Product '{product_name}' not found. Please try a different search term or use search_products to browse available items."

    product = results[0]

    # Build category path with hierarchy
    category_path = product['category'].replace('_', ' ').title()
    if product.get('subcategory'):
        category_path += f" > {product['subcategory']}"
    if product.get('genre'):
        category_path += f" > {product['genre']}"

    return f"""**{product['name']}** - Complete Overview

**Brand:** {product.get('brand', 'N/A')}
**Category:** {category_path}
**Price:** ${product['price']}

**Description:**
{product['description']}

**Availability:**
- Stock Status: {product['stock_status'].replace('_', ' ').title()}
- Units Available: {product['inventory_quantity']}

**Product ID:** {product['product_id']}

This product is available for purchase!"""


@tool
def find_similar_products(
    product_name: Annotated[str, "Product name to find similar items for"],
    limit: Annotated[int, "Number of similar products to return (1-10)"] = 3
) -> str:
    """Find products similar to the specified product based on description
    and category.

    Useful for product recommendations and alternatives. Use this when
    customers ask for "similar items", "alternatives", or "recommendations".
    """
    manager = get_vector_manager()

    # Get target product
    target_results = manager.search_products(product_name, k=1, include_scores=True)
    if not target_results:
        return f"Product '{product_name}' not found. Cannot find similar products."

    target = target_results[0]

    # Search with same category/subcategory for better similarity
    similar_results = manager.search_products(
        target['description'][:200],  # Use first 200 chars of description
        k=limit + 1,  # Get one extra to filter out original
        category=target.get('category'),
        subcategory=target.get('subcategory'),
        include_scores=True
    )

    # Filter out the original product
    similar_results = [
        r for r in similar_results
        if r['product_id'] != target['product_id']
    ][:limit]

    if not similar_results:
        return f"No similar products found for '{target['name']}'."

    output = f"Products similar to **{target['name']}**:\n\n"
    for idx, product in enumerate(similar_results, 1):
        score = product.get('_score', 0)
        output += f"{idx}. **{product['name']}** - ${product['price']} [similarity: {score:.3f}]\n"

        # Category path
        category_path = product['category']
        if product.get('subcategory'):
            category_path += f" > {product['subcategory']}"
        output += f"   Category: {category_path}\n"

        output += f"   Stock: {product['stock_status']} ({product['inventory_quantity']} units)\n"
        output += f"   {product['description'][:80]}...\n\n"

    return output


# Export tools list for LangGraph
PRODUCT_GENIUS_TOOLS = [
    search_products,
    check_inventory,
    product_overview,
    find_similar_products
]
