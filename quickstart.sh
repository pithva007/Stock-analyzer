#!/bin/bash

# Quick Start Script for Step 1 Testing
# This script helps you set up and test the authentication implementation

set -e  # Exit on error

echo "=================================="
echo "🚀 Step 1 - Quick Start Setup"
echo "=================================="
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Step 1: Check Python version
echo -e "${BLUE}📋 Checking Python version...${NC}"
python_version=$(python3 --version 2>&1 | grep -oE '[0-9]+\.[0-9]+')
echo "   Found Python $python_version"

if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)'; then
    echo -e "${RED}❌ Python 3.9+ required. Current: $python_version${NC}"
    exit 1
fi
echo -e "${GREEN}✅ Python version OK${NC}"
echo ""

# Step 2: Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo -e "${BLUE}📦 Creating virtual environment...${NC}"
    python3 -m venv venv
    echo -e "${GREEN}✅ Virtual environment created${NC}"
else
    echo -e "${GREEN}✅ Virtual environment already exists${NC}"
fi
echo ""

# Step 3: Activate virtual environment
echo -e "${BLUE}🔧 Activating virtual environment...${NC}"
source venv/bin/activate
echo -e "${GREEN}✅ Virtual environment activated${NC}"
echo ""

# Step 4: Install dependencies
echo -e "${BLUE}📥 Installing dependencies (this may take a few minutes)...${NC}"
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo -e "${GREEN}✅ Dependencies installed${NC}"
echo ""

# Step 5: Create .env file
if [ ! -f ".env" ]; then
    echo -e "${BLUE}⚙️  Creating .env file...${NC}"
    cp .env.example .env
    
    # Generate a random SECRET_KEY
    SECRET_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
    
    # Update SECRET_KEY in .env file
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        sed -i '' "s|SECRET_KEY=.*|SECRET_KEY=$SECRET_KEY|" .env
    else
        # Linux
        sed -i "s|SECRET_KEY=.*|SECRET_KEY=$SECRET_KEY|" .env
    fi
    
    echo -e "${GREEN}✅ .env file created with secure SECRET_KEY${NC}"
    echo -e "${YELLOW}⚠️  Review .env and update settings as needed${NC}"
else
    echo -e "${GREEN}✅ .env file already exists${NC}"
fi
echo ""

# Step 6: Run quick tests
echo -e "${BLUE}🧪 Running quick tests...${NC}"
python3 test_step1.py
echo ""

# Step 7: Initialize database
echo -e "${BLUE}🗄️  Initializing database...${NC}"
python3 init_auth_db.py
echo ""

# Step 8: Ask if user wants to start server
echo -e "${YELLOW}=================================="
echo "✅ Setup Complete!"
echo "==================================${NC}"
echo ""
echo "Next steps:"
echo "1. Review the .env file if needed"
echo "2. Start the server with:"
echo -e "   ${GREEN}uvicorn main:app --reload --host 0.0.0.0 --port 8000${NC}"
echo ""
echo "3. Test the API:"
echo "   - API Docs: http://localhost:8000/api/docs"
echo "   - Test endpoints using STEP1_TESTING_GUIDE.md"
echo ""

read -p "Would you like to start the server now? (y/N) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo -e "${GREEN}🚀 Starting server...${NC}"
    echo ""
    echo "Server will be available at:"
    echo "  - Main: http://localhost:8000"
    echo "  - Docs: http://localhost:8000/api/docs"
    echo ""
    echo "Press Ctrl+C to stop the server"
    echo ""
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
else
    echo ""
    echo -e "${BLUE}To start the server later, run:${NC}"
    echo "  source venv/bin/activate"
    echo "  uvicorn main:app --reload --host 0.0.0.0 --port 8000"
    echo ""
fi
