from flask import Flask, render_template, request, jsonify
from mktdummy import ZenithWebEngine
import pandas as pd
import io

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

# --- 1. SINGLE STOCK SEARCH ---
@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    ticker = data.get('ticker')
    buy_price = data.get('buy_price', 0)
    
    engine = ZenithWebEngine(ticker, buy_price)
    result = engine.get_analysis()
    return jsonify(result)

# --- 2. BULK FILE PROCESSOR (New!) ---
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"})

    try:
        # Read CSV (Expects columns: 'Symbol', 'BuyPrice')
        df = pd.read_csv(file)
        
        # Normalize column names just in case
        df.columns = [c.strip().lower() for c in df.columns]
        
        results = []
        for index, row in df.iterrows():
            # Try to find symbol and price columns
            symbol = row.get('symbol') or row.get('ticker') or row.get('stock')
            price = row.get('buyprice') or row.get('price') or row.get('buy') or 0
            
            if symbol:
                engine = ZenithWebEngine(str(symbol), price)
                data = engine.get_analysis()
                # We add a 'mini' version of data for the list view
                if "error" not in data:
                    results.append(data)
        
        return jsonify({"results": results})
        
    except Exception as e:
        return jsonify({"error": f"Processing failed: {str(e)}"})

if __name__ == '__main__':
    app.run(debug=True, port=5000)