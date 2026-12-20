"""
Indian Indices API Router
Provides endpoints for fetching and analyzing Indian market indices
"""

import asyncio
from fastapi import APIRouter, HTTPException, Query
from typing import List, Optional
import logging
from analytics.indian_indices import IndianIndicesAnalyzer, INDIAN_INDICES

logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Indian Indices"],
    prefix="/india/indices"
)

# Initialize analyzer (shared instance)
indices_analyzer = IndianIndicesAnalyzer(cache_duration=300)


@router.get("/all", summary="Get all Indian indices")
async def get_all_indices(
    category: Optional[str] = Query(None, description="Filter by category: broad_market, sectoral, volatility, market_cap")
):
    """
    Fetch real-time data for all Indian market indices.
    
    **Categories:**
    - `broad_market`: NIFTY 50, SENSEX, NIFTY 100, etc.
    - `sectoral`: NIFTY BANK, NIFTY IT, NIFTY PHARMA, etc.
    - `volatility`: INDIA VIX
    - `market_cap`: NIFTY MIDCAP, NIFTY SMALLCAP, etc.
    
    **Returns:**
    - List of all indices with current price, change, trend, and more
    """
    try:
        all_indices = await asyncio.to_thread(indices_analyzer.fetch_all_indices)

        if category:
            all_indices = [idx for idx in all_indices if idx.get("category") == category]

        expected_total = (
            len([v for v in INDIAN_INDICES.values() if v.get("category") == category])
            if category else len(INDIAN_INDICES)
        )

        return {
            "success": True,
            "count": len(all_indices),
            "expected_total": expected_total,
            "unavailable_count": max(0, expected_total - len(all_indices)),
            "category_filter": category,
            "data": all_indices
        }
    
    except Exception as e:
        logger.error(f"Error fetching all indices: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch indices: {str(e)}")


@router.get("/sector/all", summary="Get all sectoral indices grouped by sector")
async def get_sectoral_indices():
    """
    Fetch all sectoral indices grouped by their respective sectors.
    
    **Returns:**
    - Dict with sector names as keys and list of indices as values
    - Includes: Banking, IT, Pharma, Auto, FMCG, Metal, Realty, Energy, etc.
    """
    try:
        sectoral_data = await asyncio.to_thread(indices_analyzer.get_sectoral_indices)
        
        # Calculate sector summary
        sector_summary = []
        for sector, indices in sectoral_data.items():
            avg_change = sum([idx["change_pct"] for idx in indices]) / len(indices) if indices else 0
            sector_summary.append({
                "sector": sector,
                "indices_count": len(indices),
                "avg_change_pct": round(avg_change, 2),
                "trend": "UP" if avg_change > 0.1 else ("DOWN" if avg_change < -0.1 else "FLAT")
            })
        
        # Sort by performance
        sector_summary.sort(key=lambda x: x["avg_change_pct"], reverse=True)
        
        return {
            "success": True,
            "sectors_count": len(sectoral_data),
            "sector_summary": sector_summary,
            "sectoral_data": sectoral_data
        }
    
    except Exception as e:
        logger.error(f"Error fetching sectoral indices: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch sectoral indices: {str(e)}")


@router.get("/compare", summary="Compare multiple indices")
async def compare_indices(
    symbols: str = Query(..., description="Comma-separated index keys (e.g., NIFTY_50,SENSEX,NIFTY_BANK)")
):
    """
    Compare multiple indices side by side.
    
    **Example:**
    - `/india/indices/compare?symbols=NIFTY_50,SENSEX,NIFTY_BANK`
    
    **Returns:**
    - List of indices with their current data for easy comparison
    """
    try:
        index_keys = [s.strip() for s in symbols.split(",")]
        
        # Validate all keys
        invalid_keys = [k for k in index_keys if k not in INDIAN_INDICES]
        if invalid_keys:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid index keys: {', '.join(invalid_keys)}"
            )
        
        comparison_data = await asyncio.to_thread(indices_analyzer.compare_indices, index_keys)
        
        # Calculate relative performance
        if len(comparison_data) > 1:
            best_performer = max(comparison_data, key=lambda x: x["change_pct"])
            worst_performer = min(comparison_data, key=lambda x: x["change_pct"])
        else:
            best_performer = worst_performer = None
        
        return {
            "success": True,
            "indices_compared": len(comparison_data),
            "best_performer": {
                "name": best_performer["name"],
                "change_pct": best_performer["change_pct"]
            } if best_performer else None,
            "worst_performer": {
                "name": worst_performer["name"],
                "change_pct": worst_performer["change_pct"]
            } if worst_performer else None,
            "data": comparison_data
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error comparing indices: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to compare indices: {str(e)}")


@router.get("/heatmap", summary="Get sector performance heatmap data")
async def get_sector_heatmap():
    """
    Get sector performance data optimized for heatmap visualization.
    
    **Returns:**
    - List of sectors with performance metrics sorted by % change
    - Includes color intensity value for visual representation
    - Use this data to render a sector performance heatmap
    """
    try:
        heatmap_data = await asyncio.to_thread(indices_analyzer.get_heatmap_data)
        
        # Categorize sectors
        top_performers = [s for s in heatmap_data if s["change_pct"] > 1]
        bottom_performers = [s for s in heatmap_data if s["change_pct"] < -1]
        neutral = [s for s in heatmap_data if -1 <= s["change_pct"] <= 1]
        
        return {
            "success": True,
            "total_sectors": len(heatmap_data),
            "top_performers_count": len(top_performers),
            "bottom_performers_count": len(bottom_performers),
            "neutral_count": len(neutral),
            "heatmap_data": heatmap_data,
            "summary": {
                "top_3_sectors": heatmap_data[:3] if len(heatmap_data) >= 3 else heatmap_data,
                "bottom_3_sectors": heatmap_data[-3:] if len(heatmap_data) >= 3 else []
            }
        }
    
    except Exception as e:
        logger.error(f"Error generating heatmap data: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to generate heatmap: {str(e)}")


@router.get("/overview", summary="Get market overview with key indices")
async def get_market_overview():
    """
    Get overall market overview with NIFTY 50, SENSEX, BANK NIFTY, INDIA VIX, and market breadth.
    
    **Returns:**
    - Key benchmark indices
    - Market breadth (advancing vs declining indices)
    - Advance-decline ratio
    """
    try:
        overview = await asyncio.to_thread(indices_analyzer.get_market_overview)
        
        return {
            "success": True,
            "data": overview
        }
    
    except Exception as e:
        logger.error(f"Error fetching market overview: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch market overview: {str(e)}")


@router.get("/list", summary="List all available index keys")
async def list_available_indices():
    """
    Get a list of all available index keys and their metadata.
    
    **Returns:**
    - List of all supported indices with their symbols, names, and categories
    """
    indices_list = []
    
    for key, info in INDIAN_INDICES.items():
        indices_list.append({
            "index_key": key,
            "symbol": info["symbol"],
            "name": info["name"],
            "category": info["category"],
            "sector": info.get("sector", None),
            "description": info["description"]
        })
    
    return {
        "success": True,
        "total_indices": len(indices_list),
        "indices": indices_list
    }


@router.get("/{index_key}", summary="Get single index details")
async def get_index_detail(index_key: str):
    """
    Fetch detailed data for a specific index.
    
    **Available index keys:**
    - `NIFTY_50`, `SENSEX`, `NIFTY_BANK`, `NIFTY_IT`, `INDIA_VIX`, etc.
    
    **Returns:**
    - Detailed index data including price, change, 52-week high/low, volume, trend
    """
    if index_key not in INDIAN_INDICES:
        available_keys = list(INDIAN_INDICES.keys())
        raise HTTPException(
            status_code=404, 
            detail=f"Index '{index_key}' not found. Available keys: {', '.join(available_keys[:10])}..."
        )
    
    try:
        data = await asyncio.to_thread(indices_analyzer.fetch_index_data, index_key)

        if not data:
            raise HTTPException(status_code=503, detail=f"Data currently unavailable for {index_key}")
        
        return {
            "success": True,
            "data": data
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching index {index_key}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch index: {str(e)}")
