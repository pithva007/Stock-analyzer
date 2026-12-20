/**
 * Live Session Manager
 * Handles WebSocket connections, real-time price updates, and market status
 */

class LiveSessionManager {
    constructor() {
        this.websocket = null;
        this.currentTicker = null;
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 5;
        this.reconnectDelay = 2000;
        this.isConnected = false;
        this.callbacks = {
            onPriceUpdate: null,
            onMarketStatus: null,
            onConnect: null,
            onDisconnect: null,
            onError: null
        };
        this.priceUpdateInterval = null;
        this.marketStatusInterval = null;
        this.reconnectTimer = null;
        this._intentionalClose = false;
    }

    _escapeHtml(value) {
        if (window.auth && typeof window.auth.escapeHtml === 'function') {
            return window.auth.escapeHtml(value);
        }
        return String(value ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    // -------------------------------------------------------------------------
    // WebSocket Methods
    // -------------------------------------------------------------------------

    _buildWebSocketUrl(ticker) {
        const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        return `${wsProtocol}//${window.location.host}/ws/live/${encodeURIComponent(ticker)}`;
    }

    connect(ticker) {
        const normalizedTicker = String(ticker || '').trim().toUpperCase();
        if (!normalizedTicker) {
            console.warn('Cannot connect WebSocket without a valid ticker');
            return;
        }

        if (
            this.websocket &&
            this.currentTicker === normalizedTicker &&
            (this.websocket.readyState === WebSocket.OPEN || this.websocket.readyState === WebSocket.CONNECTING)
        ) {
            console.log('Already connected to', normalizedTicker);
            return;
        }

        // Close existing connection
        this.disconnect();

        this._intentionalClose = false;
        this.currentTicker = normalizedTicker;
        const wsUrl = this._buildWebSocketUrl(normalizedTicker);

        console.log('Connecting to WebSocket:', wsUrl);

        try {
            this.websocket = new WebSocket(wsUrl);

            this.websocket.onopen = () => {
                console.log('WebSocket connected for', normalizedTicker);
                this.isConnected = true;
                this.reconnectAttempts = 0;

                if (this.callbacks.onConnect) {
                    this.callbacks.onConnect(normalizedTicker);
                }

                // Update UI to show connected status
                this._updateConnectionStatus(true);
            };

            this.websocket.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    this._handlePriceUpdate(data);
                } catch (e) {
                    console.error('Error parsing WebSocket message:', e);
                }
            };

            this.websocket.onclose = (event) => {
                console.log('WebSocket disconnected:', event.code, event.reason);
                this.isConnected = false;
                this.websocket = null;
                this._updateConnectionStatus(false);

                if (this.callbacks.onDisconnect) {
                    this.callbacks.onDisconnect(normalizedTicker);
                }

                // Auto-reconnect if not intentionally closed
                if (!this._intentionalClose && event.code !== 1000 && this.reconnectAttempts < this.maxReconnectAttempts) {
                    this._scheduleReconnect();
                }
            };

            this.websocket.onerror = (error) => {
                console.error('WebSocket error:', error);
                if (this.callbacks.onError) {
                    this.callbacks.onError(error);
                }
            };

        } catch (e) {
            console.error('Failed to create WebSocket:', e);
            if (this.callbacks.onError) {
                this.callbacks.onError(e);
            }
        }
    }

    disconnect() {
        this._intentionalClose = true;
        if (this.reconnectTimer) {
            clearTimeout(this.reconnectTimer);
            this.reconnectTimer = null;
        }
        if (this.websocket) {
            this.websocket.close(1000, 'User disconnected');
            this.websocket = null;
        }
        this.currentTicker = null;
        this.isConnected = false;
        this._updateConnectionStatus(false);
    }

    _scheduleReconnect() {
        if (this.reconnectTimer) {
            clearTimeout(this.reconnectTimer);
        }
        this.reconnectAttempts++;
        const delay = this.reconnectDelay * Math.min(this.reconnectAttempts, 5);

        console.log(`Reconnecting in ${delay}ms (attempt ${this.reconnectAttempts})`);

        this.reconnectTimer = setTimeout(() => {
            this.reconnectTimer = null;
            if (this.currentTicker && !this._intentionalClose) {
                this.connect(this.currentTicker);
            }
        }, delay);
    }

    _handlePriceUpdate(data) {
        // Update live price display
        this._updatePriceDisplay(data);

        // Call registered callback
        if (this.callbacks.onPriceUpdate) {
            this.callbacks.onPriceUpdate(data);
        }

        // Update market status
        if (data.market_status) {
            this._updateMarketStatus(data.market_status);

            if (this.callbacks.onMarketStatus) {
                this.callbacks.onMarketStatus(data.market_status);
            }
        }
    }

    // -------------------------------------------------------------------------
    // REST API Methods (Fallback)
    // -------------------------------------------------------------------------

    async fetchLivePrice(ticker) {
        try {
            const response = await fetch(`/api/live/price/${encodeURIComponent(ticker)}`);
            if (!response.ok) throw new Error(`Failed to fetch price (${response.status})`);
            return await response.json();
        } catch (e) {
            console.error('Error fetching live price:', e);
            return null;
        }
    }

    async fetchMarketStatus() {
        try {
            const response = await fetch('/api/market/status');
            if (!response.ok) throw new Error(`Failed to fetch market status (${response.status})`);
            const data = await response.json();
            this._updateMarketStatus(data);
            return data;
        } catch (e) {
            console.error('Error fetching market status:', e);
            return null;
        }
    }

    async fetchIntradaySignals(ticker, interval = '5m') {
        try {
            const response = await fetch(`/api/intraday/signals/${encodeURIComponent(ticker)}?interval=${encodeURIComponent(interval)}`);
            if (!response.ok) throw new Error(`Failed to fetch signals (${response.status})`);
            return await response.json();
        } catch (e) {
            console.error('Error fetching intraday signals:', e);
            return null;
        }
    }

    async fetchIntradayIndicators(ticker, interval = '5m') {
        try {
            const response = await fetch(`/api/intraday/indicators/${encodeURIComponent(ticker)}?interval=${encodeURIComponent(interval)}`);
            if (!response.ok) throw new Error(`Failed to fetch indicators (${response.status})`);
            return await response.json();
        } catch (e) {
            console.error('Error fetching intraday indicators:', e);
            return null;
        }
    }

    // Start polling for price updates (fallback when WebSocket not available)
    startPolling(ticker, intervalMs = 5000) {
        this.stopPolling();
        this.currentTicker = ticker;

        // Initial fetch
        this.fetchLivePrice(ticker).then(data => {
            if (data) this._updatePriceDisplay(data);
        });

        // Start interval
        this.priceUpdateInterval = setInterval(async () => {
            const data = await this.fetchLivePrice(ticker);
            if (data) this._updatePriceDisplay(data);
        }, intervalMs);

        console.log('Started polling for', ticker);
    }

    stopPolling() {
        if (this.priceUpdateInterval) {
            clearInterval(this.priceUpdateInterval);
            this.priceUpdateInterval = null;
        }
    }

    // Start market status updates
    startMarketStatusUpdates(intervalMs = 60000) {
        this.stopMarketStatusUpdates();

        // Initial fetch
        this.fetchMarketStatus();

        // Start interval
        this.marketStatusInterval = setInterval(() => {
            this.fetchMarketStatus();
        }, intervalMs);
    }

    stopMarketStatusUpdates() {
        if (this.marketStatusInterval) {
            clearInterval(this.marketStatusInterval);
            this.marketStatusInterval = null;
        }
    }

    // -------------------------------------------------------------------------
    // UI Update Methods
    // -------------------------------------------------------------------------

    _updateConnectionStatus(connected) {
        const statusBadge = document.querySelector('.status-badge');

        if (statusBadge) {
            if (connected) {
                statusBadge.classList.remove('status-disconnected', 'status-closed');
                statusBadge.classList.add('status-live');
                statusBadge.innerHTML = '<span class="pulse-dot"></span> Stream Connected';
            } else {
                statusBadge.classList.remove('status-live');
                statusBadge.classList.add('status-disconnected');
                statusBadge.innerHTML = '<i class="fa-solid fa-circle-xmark"></i> Offline';
            }
        }
    }

    _updateMarketStatus(status) {
        const statusBadge = document.querySelector('.status-badge');
        const marketStatusEl = document.getElementById('market-status');
        const countdownEl = document.getElementById('market-countdown');

        if (statusBadge && status) {
            statusBadge.classList.remove('status-disconnected');
            if (status.is_open) {
                statusBadge.classList.remove('status-closed');
                statusBadge.classList.add('status-live');
                statusBadge.innerHTML = '<span class="pulse-dot"></span> Market Live';
            } else {
                statusBadge.classList.remove('status-live');
                statusBadge.classList.add('status-closed');
                statusBadge.innerHTML = '<i class="fa-solid fa-moon"></i> Market Closed';
            }
        }

        if (marketStatusEl && status && status.session) {
            marketStatusEl.textContent = String(status.session).replace('_', ' ').toUpperCase();
        }

        if (countdownEl && status && status.next_event && status.time_to_event) {
            countdownEl.textContent = `${status.next_event} in ${status.time_to_event}`;
        }
    }

    _updatePriceDisplay(data) {
        if (!data || typeof data.price !== 'number' || !Number.isFinite(data.price)) return;

        // Find all live price elements
        const livePriceEl = document.getElementById('live-price');
        const liveChangeEl = document.getElementById('live-change');
        const livePriceTickerEl = document.querySelector('.live-price-display[data-ticker]');
        const change = (typeof data.change === 'number' && Number.isFinite(data.change)) ? data.change : 0;
        const changePct = (typeof data.change_pct === 'number' && Number.isFinite(data.change_pct)) ? data.change_pct : 0;

        if (livePriceEl) {
            livePriceEl.textContent = `₹${data.price.toFixed(2)}`;
            livePriceEl.classList.remove('price-up', 'price-down');
            livePriceEl.classList.add(change >= 0 ? 'price-up' : 'price-down');
        }

        if (liveChangeEl) {
            const changeSign = change >= 0 ? '+' : '';
            liveChangeEl.textContent = `${changeSign}${change.toFixed(2)} (${changeSign}${changePct.toFixed(2)}%)`;
            liveChangeEl.classList.remove('text-green-500', 'text-red-500');
            liveChangeEl.classList.add(change >= 0 ? 'text-green-500' : 'text-red-500');
        }

        // Update any elements with matching ticker
        if (livePriceTickerEl && livePriceTickerEl.dataset.ticker === data.ticker) {
            const tickerPriceEl = livePriceTickerEl.querySelector('.price');
            if (tickerPriceEl) {
                tickerPriceEl.textContent = `₹${data.price.toFixed(2)}`;
            }
        }

        // Flash effect for price update
        if (livePriceEl) {
            livePriceEl.classList.add('price-flash');
            setTimeout(() => livePriceEl.classList.remove('price-flash'), 500);
        }
    }

    // -------------------------------------------------------------------------
    // Callback Registration
    // -------------------------------------------------------------------------

    onPriceUpdate(callback) {
        this.callbacks.onPriceUpdate = callback;
    }

    onMarketStatus(callback) {
        this.callbacks.onMarketStatus = callback;
    }

    onConnect(callback) {
        this.callbacks.onConnect = callback;
    }

    onDisconnect(callback) {
        this.callbacks.onDisconnect = callback;
    }

    onError(callback) {
        this.callbacks.onError = callback;
    }
}

// =============================================================================
// INTRADAY SIGNALS DISPLAY
// =============================================================================

class IntradaySignalsDisplay {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.currentTicker = null;
        this.updateInterval = null;
    }

    async loadSignals(ticker, interval = '5m') {
        this.currentTicker = ticker;

        const signals = await liveSession.fetchIntradaySignals(ticker, interval);

        if (signals && this.container) {
            this.render(signals);
        }

        return signals;
    }

    render(signals) {
        if (!this.container || !signals) return;
        const esc = (v) => liveSession._escapeHtml(v);
        const overallSig = String(signals.overall_signal || 'HOLD');

        const html = `
            <div class="intraday-signals-panel">
                <div class="signal-header">
                    <h3>${esc(signals.ticker)}</h3>
                    <span class="signal-badge signal-${esc(overallSig.toLowerCase())}">
                        ${esc(overallSig)}
                    </span>
                    <span class="confidence">${esc(signals.overall_confidence)}% confidence</span>
                </div>
                
                ${signals.scalping_signal ? this._renderSignal(signals.scalping_signal, 'Scalping') : ''}
                ${signals.swing_signal ? this._renderSignal(signals.swing_signal, 'Swing') : ''}
                ${signals.volume_alert ? this._renderVolumeAlert(signals.volume_alert) : ''}
                ${signals.support_resistance ? this._renderSupportResistance(signals.support_resistance) : ''}
            </div>
        `;

        this.container.innerHTML = html;
    }

    _renderSignal(signal, label) {
        const esc = (v) => liveSession._escapeHtml(v);
        const sig = String(signal.signal || 'HOLD');
        return `
            <div class="signal-card ${esc(sig.toLowerCase())}">
                <div class="signal-title">
                    <span class="label">${esc(label)} Signal</span>
                    <span class="signal-type ${esc(sig.toLowerCase())}">${esc(sig)}</span>
                </div>
                <div class="signal-details">
                    <div class="detail-row">
                        <span>Entry:</span>
                        <span>₹${esc(signal.entry_price)}</span>
                    </div>
                    <div class="detail-row">
                        <span>Target:</span>
                        <span class="text-green-500">₹${esc(signal.target_price)}</span>
                    </div>
                    <div class="detail-row">
                        <span>Stop Loss:</span>
                        <span class="text-red-500">₹${esc(signal.stop_loss)}</span>
                    </div>
                    <div class="detail-row">
                        <span>R:R Ratio:</span>
                        <span>${esc(signal.risk_reward)}:1</span>
                    </div>
                </div>
                <div class="signal-reasons">
                    ${(signal.reasons || []).map(r => `<span class="reason-tag">${esc(r)}</span>`).join('')}
                </div>
            </div>
        `;
    }

    _renderVolumeAlert(alert) {
        const esc = (v) => liveSession._escapeHtml(v);
        return `
            <div class="volume-alert ${esc(alert.alert_type)}">
                <div class="alert-icon">
                    <i class="fa-solid fa-chart-bar"></i>
                </div>
                <div class="alert-content">
                    <span class="alert-message">${esc(alert.message)}</span>
                    <span class="alert-details">Volume: ${esc(alert.volume_ratio)}x avg</span>
                </div>
            </div>
        `;
    }

    _renderSupportResistance(sr) {
        const esc = (v) => liveSession._escapeHtml(v);
        return `
            <div class="sr-levels">
                <div class="sr-header">Support & Resistance</div>
                <div class="sr-grid">
                    <div class="sr-column resistance">
                        <span class="sr-label">Resistance</span>
                        ${(sr.resistance_levels || []).slice(0, 3).map(r => `<span class="sr-level">₹${esc(r)}</span>`).join('')}
                    </div>
                    <div class="sr-column current">
                        <span class="sr-label">Current</span>
                        <span class="sr-current">₹${esc(sr.current_price)}</span>
                        <span class="sr-position">${esc(String(sr.price_position || '').replace('_', ' '))}</span>
                    </div>
                    <div class="sr-column support">
                        <span class="sr-label">Support</span>
                        ${(sr.support_levels || []).slice(0, 3).map(s => `<span class="sr-level">₹${esc(s)}</span>`).join('')}
                    </div>
                </div>
            </div>
        `;
    }

    startAutoUpdate(intervalMs = 30000) {
        this.stopAutoUpdate();

        if (this.currentTicker) {
            this.updateInterval = setInterval(() => {
                this.loadSignals(this.currentTicker);
            }, intervalMs);
        }
    }

    stopAutoUpdate() {
        if (this.updateInterval) {
            clearInterval(this.updateInterval);
            this.updateInterval = null;
        }
    }
}

// =============================================================================
// GLOBAL INSTANCE
// =============================================================================

const liveSession = new LiveSessionManager();

// Auto-start market status updates when page loads (startMarketStatusUpdates fetches immediately)
document.addEventListener('DOMContentLoaded', () => {
    liveSession.startMarketStatusUpdates(60000); // Update every minute
});

// CSS for live session elements (injected)
const liveSessionStyles = `
    .price-up { color: #10b981; }
    .price-down { color: #ef4444; }
    
    .price-flash {
        animation: priceFlash 0.5s ease-out;
    }
    
    @keyframes priceFlash {
        0% { background-color: rgba(37, 99, 235, 0.3); }
        100% { background-color: transparent; }
    }
    
    .status-disconnected {
        background: rgba(239, 68, 68, 0.15);
        color: #ef4444;
    }
    
    .status-closed {
        background: rgba(107, 114, 128, 0.15);
        color: #9ca3af;
    }
    
    .signal-badge {
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
    }
    
    .signal-buy { background: rgba(16, 185, 129, 0.2); color: #10b981; }
    .signal-sell { background: rgba(239, 68, 68, 0.2); color: #ef4444; }
    .signal-hold { background: rgba(245, 158, 11, 0.2); color: #f59e0b; }
    
    .intraday-signals-panel {
        background: var(--surface);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid var(--border);
    }
    
    .signal-header {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin-bottom: 1rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid var(--border);
    }
    
    .signal-card {
        background: var(--surface-light);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        border-left: 3px solid;
    }
    
    .signal-card.buy { border-left-color: #10b981; }
    .signal-card.sell { border-left-color: #ef4444; }
    .signal-card.hold { border-left-color: #f59e0b; }
    
    .signal-title {
        display: flex;
        justify-content: space-between;
        margin-bottom: 0.75rem;
    }
    
    .signal-details {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 0.5rem;
        font-size: 0.875rem;
    }
    
    .detail-row {
        display: flex;
        justify-content: space-between;
    }
    
    .signal-reasons {
        margin-top: 0.75rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    
    .reason-tag {
        background: rgba(37, 99, 235, 0.1);
        color: var(--primary);
        padding: 0.25rem 0.5rem;
        border-radius: 6px;
        font-size: 0.75rem;
    }
    
    .volume-alert {
        display: flex;
        align-items: center;
        gap: 1rem;
        padding: 1rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    
    .volume-alert.spike { background: rgba(16, 185, 129, 0.1); }
    .volume-alert.drought { background: rgba(239, 68, 68, 0.1); }
    .volume-alert.accumulation { background: rgba(37, 99, 235, 0.1); }
    .volume-alert.distribution { background: rgba(245, 158, 11, 0.1); }
    
    .sr-levels {
        background: var(--surface-light);
        border-radius: 12px;
        padding: 1rem;
    }
    
    .sr-header {
        font-weight: 600;
        margin-bottom: 1rem;
        text-align: center;
    }
    
    .sr-grid {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 1rem;
        text-align: center;
    }
    
    .sr-label {
        font-size: 0.7rem;
        color: var(--text-muted);
        text-transform: uppercase;
        display: block;
        margin-bottom: 0.5rem;
    }
    
    .sr-level {
        display: block;
        font-size: 0.875rem;
        padding: 0.25rem 0;
    }
    
    .sr-column.resistance .sr-level { color: #ef4444; }
    .sr-column.support .sr-level { color: #10b981; }
    .sr-current {
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--primary);
    }
    
    .sr-position {
        display: block;
        font-size: 0.75rem;
        color: var(--text-muted);
        text-transform: capitalize;
    }
`;

// Inject styles
const styleSheet = document.createElement('style');
styleSheet.textContent = liveSessionStyles;
document.head.appendChild(styleSheet);
