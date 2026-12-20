// AI Chatbot Widget JavaScript - Enhanced Version
let chatSessionId = generateChatSessionId();
let chatOpen = false;
let isTyping = false;

function generateChatSessionId() {
    const suffix = (window.crypto && crypto.randomUUID)
        ? crypto.randomUUID()
        : `${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
    return `user_${suffix}`;
}

window.addEventListener('zenith:auth-changed', () => {
    chatSessionId = generateChatSessionId();
});

// Initialize chatbot widget
function initChatbot() {
    const chatHTML = `
        <!-- Chat Toggle Button -->
        <button id="chatToggle" onclick="toggleChat()" 
                class="fixed bottom-6 right-6 w-16 h-16 rounded-full shadow-2xl flex items-center justify-center z-50 transition-all duration-300 hover:scale-110 hover:shadow-blue-500/50"
                style="background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%); box-shadow: 0 8px 32px rgba(37, 99, 235, 0.4);">
            <i id="chatIcon" class="fa-solid fa-comments text-white text-2xl"></i>
            <span id="chatPulse" class="absolute -top-1 -right-1 w-4 h-4 bg-green-500 rounded-full animate-pulse border-2 border-white"></span>
        </button>

        <!-- Chat Window -->
        <div id="chatWindow" class="fixed bottom-24 right-6 w-[420px] bg-gradient-to-b from-slate-900 to-slate-950 border border-slate-700/50 rounded-3xl shadow-2xl z-40 transition-all duration-300 transform scale-0 origin-bottom-right overflow-hidden"
             style="height: 650px; max-height: calc(100vh - 120px); display: none; flex-direction: column; box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);">
            
            <!-- Header -->
            <div class="p-5 relative overflow-hidden" style="background: linear-gradient(135deg, #1e40af 0%, #7c3aed 50%, #db2777 100%);">
                <div class="absolute inset-0 bg-black/10"></div>
                <div class="relative flex justify-between items-center">
                    <div class="flex items-center gap-3">
                        <div class="w-12 h-12 rounded-2xl bg-white/20 backdrop-blur flex items-center justify-center">
                            <i class="fa-solid fa-robot text-white text-xl"></i>
                        </div>
                        <div>
                            <h3 class="text-white font-bold text-lg tracking-tight">AI Investment Advisor</h3>
                            <div class="flex items-center gap-2">
                                <span class="w-2 h-2 bg-green-400 rounded-full animate-pulse"></span>
                                <p class="text-white/80 text-xs">Powered by ML & Real-time Analytics</p>
                            </div>
                        </div>
                    </div>
                    <div class="flex gap-2">
                        <button onclick="clearChatHistory()" class="w-8 h-8 rounded-lg bg-white/10 hover:bg-white/20 flex items-center justify-center transition-all" title="Clear Chat">
                            <i class="fa-solid fa-trash text-white/70 text-sm"></i>
                        </button>
                        <button onclick="toggleChat()" class="w-8 h-8 rounded-lg bg-white/10 hover:bg-white/20 flex items-center justify-center transition-all">
                            <i class="fa-solid fa-times text-white text-lg"></i>
                        </button>
                    </div>
                </div>
            </div>
            
            <!-- Messages Container -->
            <div id="chatMessages" class="flex-1 overflow-y-auto p-5 space-y-4" style="background: linear-gradient(180deg, rgba(15, 23, 42, 0.95) 0%, rgba(15, 23, 42, 1) 100%);">
                <!-- Welcome message -->
                <div class="flex items-start gap-3 animate-fadeIn">
                    <div class="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center flex-shrink-0 shadow-lg">
                        <i class="fa-solid fa-robot text-white text-sm"></i>
                    </div>
                    <div class="flex-1 bg-slate-800/80 backdrop-blur rounded-2xl rounded-tl-md p-4 shadow-lg border border-slate-700/50">
                        <p class="text-slate-100 text-sm font-medium mb-3">👋 Hello! I'm your AI-powered investment advisor.</p>
                        <div class="space-y-2 text-xs text-slate-400">
                            <div class="flex items-center gap-2">
                                <i class="fa-solid fa-chart-line text-blue-400 w-4"></i>
                                <span>Stock buy/sell recommendations with ML predictions</span>
                            </div>
                            <div class="flex items-center gap-2">
                                <i class="fa-solid fa-shield-halved text-green-400 w-4"></i>
                                <span>Portfolio risk analysis & optimization</span>
                            </div>
                            <div class="flex items-center gap-2">
                                <i class="fa-solid fa-newspaper text-yellow-400 w-4"></i>
                                <span>Market insights & sentiment analysis</span>
                            </div>
                            <div class="flex items-center gap-2">
                                <i class="fa-solid fa-coins text-purple-400 w-4"></i>
                                <span>Investment planning & allocation</span>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Suggested Prompts -->
            <div id="suggestedPrompts" class="px-5 py-3 border-t border-slate-700/50 bg-slate-900/50">
                <p class="text-xs text-slate-500 mb-2 font-medium">💡 Quick questions:</p>
                <div class="flex flex-wrap gap-2">
                    <button onclick="sendQuickPrompt('Should I buy TCS today?')" 
                            class="px-3 py-1.5 text-xs bg-slate-800 border border-slate-600 rounded-full hover:bg-blue-900/50 hover:border-blue-500 hover:text-blue-300 transition-all duration-200">
                        📈 Buy TCS?
                    </button>
                    <button onclick="sendQuickPrompt('Should I buy RELIANCE today?')" 
                            class="px-3 py-1.5 text-xs bg-slate-800 border border-slate-600 rounded-full hover:bg-blue-900/50 hover:border-blue-500 hover:text-blue-300 transition-all duration-200">
                        📈 Buy RELIANCE?
                    </button>
                    <button onclick="sendQuickPrompt('Analyze INFY stock')" 
                            class="px-3 py-1.5 text-xs bg-slate-800 border border-slate-600 rounded-full hover:bg-green-900/50 hover:border-green-500 hover:text-green-300 transition-all duration-200">
                        🔍 Analyze INFY
                    </button>
                    <button onclick="sendQuickPrompt('How risky is my portfolio?')" 
                            class="px-3 py-1.5 text-xs bg-slate-800 border border-slate-600 rounded-full hover:bg-yellow-900/50 hover:border-yellow-500 hover:text-yellow-300 transition-all duration-200">
                        ⚖️ Portfolio Risk
                    </button>
                </div>
            </div>
            
            <!-- Input Area -->
            <div class="p-4 border-t border-slate-700/50 bg-slate-900">
                <div class="flex gap-3">
                    <input type="text" id="chatInput" 
                           placeholder="Ask about any stock (e.g., TCS, RELIANCE, INFY)..." 
                           class="flex-1 bg-slate-800 border border-slate-600 rounded-xl px-4 py-3 text-sm text-slate-100 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 transition-all placeholder-slate-500"
                           onkeypress="if(event.key==='Enter' && !isTyping) sendChatMessage()">
                    <button onclick="sendChatMessage()" id="sendBtn"
                            class="px-5 py-3 rounded-xl font-semibold transition-all duration-200 flex items-center gap-2"
                            style="background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);">
                        <span class="text-white text-sm">Send</span>
                        <i class="fa-solid fa-paper-plane text-white"></i>
                    </button>
                </div>
            </div>
        </div>
        
        <style>
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(10px); }
                to { opacity: 1; transform: translateY(0); }
            }
            .animate-fadeIn { animation: fadeIn 0.3s ease-out; }
            
            #chatMessages::-webkit-scrollbar { width: 6px; }
            #chatMessages::-webkit-scrollbar-track { background: transparent; }
            #chatMessages::-webkit-scrollbar-thumb { background: #475569; border-radius: 3px; }
            #chatMessages::-webkit-scrollbar-thumb:hover { background: #64748b; }
        </style>
    `;

    document.body.insertAdjacentHTML('beforeend', chatHTML);
}

function toggleChat() {
    chatOpen = !chatOpen;
    const chatWindow = document.getElementById('chatWindow');
    const chatIcon = document.getElementById('chatIcon');
    const chatPulse = document.getElementById('chatPulse');

    if (chatOpen) {
        chatWindow.style.display = 'flex';
        setTimeout(() => {
            chatWindow.classList.remove('scale-0');
            chatWindow.classList.add('scale-100');
        }, 10);
        chatIcon.className = 'fa-solid fa-times text-white text-2xl';
        chatPulse.style.display = 'none';
    } else {
        chatWindow.classList.remove('scale-100');
        chatWindow.classList.add('scale-0');
        setTimeout(() => {
            chatWindow.style.display = 'none';
        }, 300);
        chatIcon.className = 'fa-solid fa-comments text-white text-2xl';
        chatPulse.style.display = 'block';
    }
}

function sendQuickPrompt(message) {
    document.getElementById('chatInput').value = message;
    sendChatMessage();
}

async function clearChatHistory() {
    const oldSessionId = chatSessionId;
    chatSessionId = generateChatSessionId();
    if (window.auth && window.auth.isAuthenticated()) {
        try {
            await window.auth.authFetch(`/api/chat/session/${encodeURIComponent(oldSessionId)}`, {
                method: 'DELETE'
            });
        } catch (e) {
            console.warn('Failed to clear remote chat session:', e);
        }
    }
    const messagesContainer = document.getElementById('chatMessages');
    messagesContainer.innerHTML = `
        <div class="flex items-start gap-3 animate-fadeIn">
            <div class="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center flex-shrink-0 shadow-lg">
                <i class="fa-solid fa-robot text-white text-sm"></i>
            </div>
            <div class="flex-1 bg-slate-800/80 backdrop-blur rounded-2xl rounded-tl-md p-4 shadow-lg border border-slate-700/50">
                <p class="text-slate-100 text-sm">🔄 Chat cleared! How can I help you with your investments?</p>
            </div>
        </div>
    `;
}

async function sendChatMessage() {
    const input = document.getElementById('chatInput');
    const message = input.value.trim();

    if (!message || isTyping) return;

    if (window.auth && !window.auth.isAuthenticated()) {
        window.auth.openModal('login', 'Please sign in to chat with the AI Investment Advisor.');
        return;
    }

    isTyping = true;

    // Add user message to UI
    addMessageToChat('user', message);
    input.value = '';

    // Show typing indicator
    showTypingIndicator();

    try {
        // Read live portfolio from main app helper
        const portfolio = typeof window.getPortfolioData === 'function'
            ? window.getPortfolioData()
            : (window.portfolioData || []);

        const fetcher = (window.auth && window.auth.authFetch) ? window.auth.authFetch : fetch;

        // Call protected chatbot API with JWT
        const response = await fetcher('/api/chat/advisor', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: message,
                session_id: chatSessionId,
                user_portfolio: {
                    holdings: portfolio.map(p => ({
                        ticker: p.ticker || p.symbol,
                        quantity: p.shares || p.qty,
                        avg_price: p.avgPrice || p.avg
                    })),
                    cash_balance: 0
                }
            })
        });

        const data = await response.json().catch(() => ({}));

        // Remove typing indicator
        removeTypingIndicator();

        if (!response.ok) {
            const detail = (window.auth && window.auth.extractErrorMessage)
                ? window.auth.extractErrorMessage(data, `Request failed (${response.status})`)
                : (data.detail || data.error || `Request failed (${response.status})`);
            const prefix = response.status === 401 ? '🔒 ' : '❌ ';
            addMessageToChat('bot', `${prefix}${detail}`, { action: 'ERROR' });
        } else if (typeof data.response !== 'string') {
            addMessageToChat('bot', '❌ Unexpected response from advisor. Please try again.', { action: 'ERROR' });
        } else {
            addMessageToChat('bot', data.response, data);
        }

    } catch (error) {
        removeTypingIndicator();
        addMessageToChat('bot', '❌ Sorry, I encountered an error. Please try again.', { action: 'ERROR' });
        console.error('Chat error:', error);
    }

    isTyping = false;
}

function addMessageToChat(sender, message, metadata = {}) {
    const messagesContainer = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'flex items-start gap-3 animate-fadeIn';

    if (sender === 'user') {
        messageDiv.innerHTML = `
            <div class="flex-1"></div>
            <div class="bg-gradient-to-r from-blue-600 to-blue-700 rounded-2xl rounded-tr-md p-4 text-sm text-white max-w-[85%] shadow-lg">
                ${escapeHtml(message)}
            </div>
            <div class="w-10 h-10 rounded-xl bg-slate-700 flex items-center justify-center flex-shrink-0">
                <i class="fa-solid fa-user text-slate-300 text-sm"></i>
            </div>
        `;
    } else {
        // Escape HTML first to prevent XSS, then apply safe markdown formatting
        let formattedMessage = escapeHtml(message)
            .replace(/\*\*(.*?)\*\*/g, '<strong class="text-white">$1</strong>')
            .replace(/_(.*?)_/g, '<em>$1</em>')
            .replace(/•/g, '<span class="text-blue-400">•</span>')
            .replace(/✅/g, '<span class="text-2xl">✅</span>')
            .replace(/❌/g, '<span class="text-2xl">❌</span>')
            .replace(/🟢/g, '<span class="text-2xl">🟢</span>')
            .replace(/🔴/g, '<span class="text-2xl">🔴</span>')
            .replace(/🟡/g, '<span class="text-2xl">🟡</span>')
            .replace(/\n/g, '<br>');

        // Determine action color
        let actionBadge = '';
        const action = metadata.action || '';
        if (action.includes('BUY')) {
            actionBadge = '<span class="inline-block px-2 py-0.5 bg-green-500/20 text-green-400 text-xs rounded-full mb-2">BUY Signal</span>';
        } else if (action.includes('SELL')) {
            actionBadge = '<span class="inline-block px-2 py-0.5 bg-red-500/20 text-red-400 text-xs rounded-full mb-2">SELL Signal</span>';
        } else if (action === 'HOLD') {
            actionBadge = '<span class="inline-block px-2 py-0.5 bg-yellow-500/20 text-yellow-400 text-xs rounded-full mb-2">HOLD</span>';
        }

        messageDiv.innerHTML = `
            <div class="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center flex-shrink-0 shadow-lg">
                <i class="fa-solid fa-robot text-white text-sm"></i>
            </div>
            <div class="flex-1 bg-slate-800/80 backdrop-blur rounded-2xl rounded-tl-md p-4 shadow-lg border border-slate-700/50 max-w-[85%]">
                ${actionBadge}
                <div class="text-sm text-slate-200 leading-relaxed" style="white-space: pre-wrap;">
                    ${formattedMessage}
                </div>
            </div>
        `;
    }

    messagesContainer.appendChild(messageDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function showTypingIndicator() {
    const messagesContainer = document.getElementById('chatMessages');
    const indicator = document.createElement('div');
    indicator.id = 'typingIndicator';
    indicator.className = 'flex items-start gap-3 animate-fadeIn';
    indicator.innerHTML = `
        <div class="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center flex-shrink-0 shadow-lg">
            <i class="fa-solid fa-robot text-white text-sm"></i>
        </div>
        <div class="bg-slate-800/80 backdrop-blur rounded-2xl rounded-tl-md p-4 shadow-lg border border-slate-700/50">
            <div class="flex items-center gap-2">
                <div class="flex gap-1">
                    <div class="w-2 h-2 bg-blue-500 rounded-full animate-bounce" style="animation-delay: 0s"></div>
                    <div class="w-2 h-2 bg-blue-500 rounded-full animate-bounce" style="animation-delay: 0.15s"></div>
                    <div class="w-2 h-2 bg-blue-500 rounded-full animate-bounce" style="animation-delay: 0.3s"></div>
                </div>
                <span class="text-xs text-slate-400 ml-2">Analyzing with AI...</span>
            </div>
        </div>
    `;
    messagesContainer.appendChild(indicator);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function removeTypingIndicator() {
    const indicator = document.getElementById('typingIndicator');
    if (indicator) indicator.remove();
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Initialize chatbot when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initChatbot);
} else {
    initChatbot();
}
