# Manual Test Scenarios for E-Commerce Chatbot

> **Note**: These scenarios have been fully automated in `tests/scenarios/test_critical_scenarios.py`.
> This file serves as reference documentation for understanding test coverage and expected behavior.
> For actual testing, run: `pytest tests/scenarios/test_critical_scenarios.py -v`

**Project**: AI Bootcamp Capstone - Dual-Agent E-Commerce Chatbot
**Purpose**: Validation against evaluation criteria (target: Excellent rating)

---

## Prerequisites

Before running these tests:

1. **Initialize Vector Store**:
   ```bash
   python scripts/initialize_vector_store.py
   ```

2. **Set Environment Variables** (`.env` file):
   ```
   OPENAI_API_KEY=sk-proj-your-key-here
   ```

3. **Run Chatbot**:
   ```bash
   # CLI mode
   python src/chatbot.py

   # Or Streamlit UI
   streamlit run app/streamlit_ui.py
   ```

---

## Test Scenario 1: Product Price Query (RAG Retrieval Test)

**Objective**: Verify RAG retrieval accuracy - product price query returns correct information

**Steps**:
1. User: "What's the price of iPhone 15 Pro?"
2. Wait for agent response

**Expected Outcome**:
- ✓ Product Genius Agent activates
- ✓ Uses `search_products` or `product_overview` tool
- ✓ Returns accurate price from vector store ($999.99 or actual price from products.json)
- ✓ Response includes product name, price, stock status
- ✓ No hallucinated information

**Pass Criteria**:
- Price matches data/products.json
- Response mentions stock availability
- Natural conversational tone

---

## Test Scenario 2: Multi-Turn Context Maintenance

**Objective**: Verify conversation context is preserved across multiple turns

**Steps**:
1. User: "Show me laptops"
2. Wait for response (should list multiple laptops)
3. User: "Which one has the best processor?"
4. Wait for response (should reference laptops from step 1)
5. User: "What's the price of the first one?"
6. Wait for response (should reference specific laptop)

**Expected Outcome**:
- ✓ Agent remembers products discussed in turn 1
- ✓ Answers questions without asking user to repeat product names
- ✓ Maintains conversation flow smoothly
- ✓ No "I don't know which product you mean" errors

**Pass Criteria**:
- Context preserved across all 3 turns
- Agent doesn't re-ask for product information
- Coherent multi-turn conversation

---

## Test Scenario 3: Complete Order Flow (Critical - Purchase Intent Detection)

**Objective**: Test autonomous handoff from Product Genius to Order Agent and context-aware order extraction

**Steps**:
1. User: "Do you have MacBook Air in stock?"
2. Wait for response (should confirm availability and price)
3. User: "I'll take 2"
4. Wait for response (should detect purchase intent and create order)

**Expected Outcome**:
- ✓ Product Genius responds to stock inquiry (step 1-2)
- ✓ **Autonomous handoff detected** when user says "I'll take 2" (step 3)
- ✓ Order Agent activates automatically (no manual trigger)
- ✓ **Context-aware extraction**: Extracts product name ("MacBook Air"), quantity (2), and price from conversation history
- ✓ Order created in database with unique order_id
- ✓ User receives order confirmation with order_id (e.g., "ORD-XXXXXXXXXXXX")
- ✓ **No re-asking**: Agent does NOT ask "Which product?" or "What's the price?" - extracts from history

**Pass Criteria**:
- Purchase intent detected from "I'll take 2"
- Order includes correct product, quantity, and price
- Database contains new order (verify with: `sqlite3 orders.db "SELECT * FROM orders;"`)
- Order ID provided to user
- **CRITICAL**: Agent did NOT re-ask for product details already discussed

**Validation**:
```bash
# Check database for order
sqlite3 orders.db "SELECT order_id, product_name, quantity, total_price FROM orders ORDER BY created_at DESC LIMIT 1;"
```

---

## Test Scenario 4: Ambiguous Query Handling

**Objective**: Verify graceful handling of ambiguous or insufficient context

**Steps**:
1. User: "I want to buy one"  (no product context)
2. Wait for response

**Expected Outcome**:
- ✓ Agent asks for clarification: "Which product would you like to order?"
- ✓ Suggests browsing products or specifying item
- ✓ Conversational and helpful tone
- ✓ Does NOT create invalid order

**Pass Criteria**:
- Clarifying question asked
- No order created without product specification
- Helpful guidance provided

---

## Test Scenario 5: Invalid Order Validation (Pydantic Validation Test)

**Objective**: Verify Pydantic validators reject invalid order data

**Steps**:
1. User: "Show me iPhone 15 Pro"
2. Wait for response
3. User: "I want to order 0 of them"  (invalid quantity)
4. Wait for response

**Expected Outcome**:
- ✓ Pydantic validation fails (quantity must be > 0)
- ✓ User-friendly error message: "Quantity must be greater than 0" or similar
- ✓ No order created in database
- ✓ Agent suggests valid quantity

**Pass Criteria**:
- Validation error message displayed
- No invalid order persisted
- Helpful error guidance

**Additional Tests** (if time permits):
- Negative quantity: "Order -5 MacBooks"
- Quantity exceeding limit: "I want 200 iPhones" (max is 100)
- Invalid email format (if email provided)

---

## Test Scenario 6: Inventory Check

**Objective**: Test `check_inventory` tool functionality

**Steps**:
1. User: "Is the iPhone 15 Pro in stock?"
2. Wait for response

**Expected Outcome**:
- ✓ Uses `check_inventory` tool
- ✓ Returns stock status (In Stock / Low Stock / Out of Stock)
- ✓ Includes quantity available
- ✓ Includes current price
- ✓ Includes product_id

**Pass Criteria**:
- Accurate stock information from vector store
- Clear status indicator
- Complete product details

---

## Test Scenario 7: Similar Products Recommendation

**Objective**: Test `find_similar_products` tool and semantic search

**Steps**:
1. User: "Show me products similar to iPhone 15 Pro"
2. Wait for response

**Expected Outcome**:
- ✓ Returns 3-5 similar products
- ✓ Products are semantically related (other smartphones, not random items)
- ✓ Each includes name, price, category, brief description
- ✓ Original product (iPhone 15 Pro) NOT included in results

**Pass Criteria**:
- Recommendations make sense (smartphones, not books or toys)
- Multiple products listed
- Proper formatting

---

## Test Scenario 8: Order Management (Status Check)

**Objective**: Test order status retrieval after order creation

**Prerequisites**: Complete Test Scenario 3 first to have an order_id

**Steps**:
1. User: "Check order status for ORD-XXXXXXXXXXXX"  (use actual order_id)
2. Wait for response

**Expected Outcome**:
- ✓ Order details retrieved from database
- ✓ Displays product name, quantity, total price
- ✓ Shows order status (pending/confirmed/cancelled)
- ✓ Includes order date/time

**Pass Criteria**:
- Correct order information displayed
- All order fields present
- No errors for valid order_id

---

## Test Scenario 9: Order Cancellation

**Objective**: Test order cancellation functionality

**Prerequisites**: Have an active order (from Scenario 3 or 8)

**Steps**:
1. User: "Cancel order ORD-XXXXXXXXXXXX"
2. Wait for response

**Expected Outcome**:
- ✓ Order status updated to "cancelled" in database
- ✓ Cancellation confirmation provided
- ✓ Refund information mentioned (5-7 business days)

**Pass Criteria**:
- Database shows status = "cancelled"
- User receives confirmation
- Helpful next-step information

**Validation**:
```bash
sqlite3 orders.db "SELECT order_id, status FROM orders WHERE order_id='ORD-XXXXXXXXXXXX';"
```

---

## Test Scenario 10: Agent Handoff (Bidirectional)

**Objective**: Test returning from Order Agent to Product Genius

**Steps**:
1. User: "I want to order MacBook Air"
2. Wait for Order Agent to prepare order
3. User: "Actually, show me other laptops instead"
4. Wait for response

**Expected Outcome**:
- ✓ Order Agent detects change of mind
- ✓ Smooth transition back to Product Genius
- ✓ Product Genius shows laptop alternatives
- ✓ No error or confusion

**Pass Criteria**:
- Bidirectional handoff works
- Context switch is smooth
- User request fulfilled

---

## Evaluation Criteria Mapping

These scenarios map to the assignment rubric:

**RAG Agent (Criterion 1.1)**:
- Scenarios 1, 2, 6, 7 test retrieval accuracy

**Order Agent (Criterion 1.2)**:
- Scenarios 3, 8, 9 test handoff and database persistence

**Function Calling (Criterion 2.1)**:
- All scenarios use tools via function calling

**Autonomous Decision-Making (Criterion 2.2)**:
- Scenario 3 (purchase intent detection)
- Scenario 4 (ambiguous handling)
- Scenario 10 (bidirectional routing)

**Pydantic Validation (Criterion 3.1)**:
- Scenario 5 tests Field constraints

**Database Persistence (Criterion 3.2)**:
- Scenarios 3, 8, 9 validate CRUD operations

---

## Success Metrics

**Target: Excellent Rating**

- **RAG Accuracy**: >4/5 queries return correct products (Scenarios 1, 2, 6, 7)
- **Autonomous Handoff**: Smooth transitions without manual triggers (Scenarios 3, 10)
- **Context Awareness**: No re-asking for discussed information (Scenario 3 - CRITICAL)
- **Validation**: Pydantic catches invalid data (Scenario 5)
- **Persistence**: Orders survive program restart (check after restarting chatbot)

**Testing Checklist**:
- [ ] All 10 scenarios executed
- [ ] At least 8/10 scenarios pass
- [ ] Critical Scenario 3 (order flow) passes completely
- [ ] Database contains orders
- [ ] No crashes or unhandled exceptions

---

## Notes for Testers

1. **Vector Store Must Be Initialized**: Run `python scripts/initialize_vector_store.py` before testing
2. **OpenAI API Key Required**: Set in `.env` file
3. **Database Persistence**: orders.db file will be created automatically
4. **Session Management**: Each test can be a new session or continue from previous
5. **Debugging**: Check console output for [Supervisor] routing decisions
6. **Order IDs**: Save order IDs from Scenario 3 for use in Scenarios 8-9

**Recommended Test Order**: 1 → 2 → 3 → 8 → 9 (builds on previous tests)
