#!/bin/bash

# Indian Indices API - Example cURL Commands
# Make sure your server is running: uvicorn main:app --reload

BASE_URL="http://localhost:8000/api/v1"

echo "════════════════════════════════════════════════════════════════"
echo "  INDIAN INDICES API - EXAMPLE REQUESTS"
echo "════════════════════════════════════════════════════════════════"
echo ""

echo "1️⃣  GET ALL INDICES"
echo "   curl ${BASE_URL}/india/indices/all | jq"
echo ""

echo "2️⃣  GET NIFTY 50 DETAILS"
echo "   curl ${BASE_URL}/india/indices/NIFTY_50 | jq"
echo ""

echo "3️⃣  GET SENSEX DETAILS"
echo "   curl ${BASE_URL}/india/indices/SENSEX | jq"
echo ""

echo "4️⃣  COMPARE INDICES"
echo "   curl '${BASE_URL}/india/indices/compare?symbols=NIFTY_50,SENSEX,NIFTY_BANK' | jq"
echo ""

echo "5️⃣  MARKET OVERVIEW"
echo "   curl ${BASE_URL}/india/indices/overview | jq"
echo ""

echo "6️⃣  SECTOR HEATMAP"
echo "   curl ${BASE_URL}/india/indices/heatmap | jq"
echo ""

echo "7️⃣  ALL SECTORAL INDICES"
echo "   curl ${BASE_URL}/india/indices/sector/all | jq"
echo ""

echo "8️⃣  FILTER BY CATEGORY"
echo "   curl '${BASE_URL}/india/indices/all?category=sectoral' | jq"
echo ""

echo "9️⃣  LIST ALL AVAILABLE INDICES"
echo "   curl ${BASE_URL}/india/indices/list | jq"
echo ""

echo "════════════════════════════════════════════════════════════════"
echo ""
echo "💡 TIP: Install jq for pretty JSON: brew install jq"
echo ""
