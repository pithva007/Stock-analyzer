// Shared Authentication Client & Modal UI for Zenith Pro AI
(function () {
    const TOKEN_KEY = 'zenith_auth_token';
    const USER_KEY = 'zenith_auth_user';

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text == null ? '' : String(text);
        return div.innerHTML;
    }

    function getToken() {
        try {
            return localStorage.getItem(TOKEN_KEY) || '';
        } catch (e) {
            return '';
        }
    }

    function getUser() {
        try {
            const raw = localStorage.getItem(USER_KEY);
            return raw ? JSON.parse(raw) : null;
        } catch (e) {
            return null;
        }
    }

    function isAuthenticated() {
        return Boolean(getToken() && getUser());
    }

    function saveSession(token, user) {
        try {
            if (token) localStorage.setItem(TOKEN_KEY, token);
            if (user) localStorage.setItem(USER_KEY, JSON.stringify(user));
        } catch (e) {
            console.error('Failed to persist auth session:', e);
        }
        renderNavControls();
        dispatchAuthChange();
    }

    function clearSession(silent = false) {
        try {
            localStorage.removeItem(TOKEN_KEY);
            localStorage.removeItem(USER_KEY);
        } catch (e) {
            console.error('Failed to clear auth session:', e);
        }
        renderNavControls();
        if (!silent) dispatchAuthChange();
    }

    function dispatchAuthChange() {
        window.dispatchEvent(
            new CustomEvent('zenith:auth-changed', { detail: { user: getUser() } })
        );
    }

    function extractErrorMessage(data, fallback) {
        if (!data) return fallback;
        if (typeof data.detail === 'string') return data.detail;
        if (Array.isArray(data.detail) && data.detail.length > 0) {
            return data.detail.map(err => err.msg || String(err)).join('; ');
        }
        if (typeof data.error === 'string') return data.error;
        if (typeof data.message === 'string') return data.message;
        return fallback;
    }

    async function authFetch(url, options = {}) {
        const headers = new Headers(options.headers || {});
        const token = getToken();
        if (token && !headers.has('Authorization')) {
            headers.set('Authorization', `Bearer ${token}`);
        }
        const response = await fetch(url, { ...options, headers });
        if (response.status === 401) {
            const hadToken = Boolean(token);
            clearSession();
            openModal(
                'login',
                hadToken
                    ? 'Your session expired or was revoked. Please sign in again.'
                    : 'Please sign in or create an account to use this feature.'
            );
        }
        return response;
    }

    function injectStylesAndModal() {
        if (document.getElementById('zenithAuthModal')) return;

        const style = document.createElement('style');
        style.id = 'zenithAuthStyles';
        style.textContent = `
            .zp-auth-backdrop {
                position: fixed;
                inset: 0;
                background: rgba(2, 6, 23, 0.78);
                backdrop-filter: blur(6px);
                z-index: 1200;
                display: none;
                align-items: center;
                justify-content: center;
                padding: 1rem;
            }
            .zp-auth-backdrop.open { display: flex; }
            .zp-auth-dialog {
                width: 100%;
                max-width: 430px;
                background: #0f172a;
                color: #f8fafc;
                border: 1px solid #334155;
                border-radius: 18px;
                box-shadow: 0 25px 60px rgba(0, 0, 0, 0.55);
                overflow: hidden;
                font-family: 'Inter', sans-serif;
            }
            .zp-auth-header {
                padding: 1.15rem 1.4rem;
                background: linear-gradient(135deg, #1d4ed8 0%, #7c3aed 100%);
                display: flex;
                align-items: center;
                justify-content: space-between;
            }
            .zp-auth-header h3 { margin: 0; font-size: 1.05rem; font-weight: 700; color: #fff; }
            .zp-auth-close {
                background: rgba(255,255,255,0.16);
                border: none;
                color: #fff;
                width: 32px;
                height: 32px;
                border-radius: 8px;
                cursor: pointer;
                font-size: 1rem;
            }
            .zp-auth-close:hover { background: rgba(255,255,255,0.28); }
            .zp-auth-body { padding: 1.35rem 1.4rem 1.5rem; }
            .zp-auth-tabs {
                display: flex;
                gap: 0.45rem;
                background: #1e293b;
                padding: 0.25rem;
                border-radius: 10px;
                margin-bottom: 1rem;
            }
            .zp-auth-tab {
                flex: 1;
                padding: 0.5rem 0.75rem;
                border: none;
                border-radius: 8px;
                background: transparent;
                color: #94a3b8;
                font-size: 0.85rem;
                font-weight: 600;
                cursor: pointer;
            }
            .zp-auth-tab.active { background: #2563eb; color: #fff; }
            .zp-auth-alert {
                display: none;
                margin-bottom: 0.85rem;
                padding: 0.65rem 0.8rem;
                border-radius: 10px;
                font-size: 0.82rem;
                line-height: 1.4;
            }
            .zp-auth-alert.show { display: block; }
            .zp-auth-alert.error { background: rgba(239,68,68,0.14); border: 1px solid rgba(239,68,68,0.45); color: #fca5a5; }
            .zp-auth-alert.info { background: rgba(59,130,246,0.14); border: 1px solid rgba(59,130,246,0.45); color: #93c5fd; }
            .zp-auth-alert.success { background: rgba(16,185,129,0.14); border: 1px solid rgba(16,185,129,0.45); color: #6ee7b7; }
            .zp-auth-field { margin-bottom: 0.85rem; }
            .zp-auth-field label {
                display: block;
                font-size: 0.78rem;
                font-weight: 600;
                color: #cbd5e1;
                margin-bottom: 0.35rem;
            }
            .zp-auth-field input {
                width: 100%;
                box-sizing: border-box;
                padding: 0.65rem 0.85rem;
                border-radius: 10px;
                background: #1e293b;
                border: 1px solid #334155;
                color: #f8fafc;
                font-size: 0.9rem;
                outline: none;
            }
            .zp-auth-field input:focus { border-color: #3b82f6; box-shadow: 0 0 0 3px rgba(59,130,246,0.18); }
            .zp-auth-hint { font-size: 0.72rem; color: #94a3b8; margin-top: 0.25rem; }
            .zp-auth-submit {
                width: 100%;
                padding: 0.72rem 1rem;
                border: none;
                border-radius: 10px;
                background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
                color: #fff;
                font-size: 0.9rem;
                font-weight: 700;
                cursor: pointer;
                margin-top: 0.25rem;
            }
            .zp-auth-submit:disabled { opacity: 0.65; cursor: not-allowed; }
            .zp-auth-danger {
                width: 100%;
                padding: 0.65rem 1rem;
                border: 1px solid rgba(239,68,68,0.45);
                border-radius: 10px;
                background: rgba(239,68,68,0.12);
                color: #fca5a5;
                font-size: 0.86rem;
                font-weight: 600;
                cursor: pointer;
                margin-top: 0.75rem;
            }
            .zp-auth-danger:hover { background: rgba(239,68,68,0.22); }
            .zp-auth-nav-btn {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.5rem 0.9rem;
                border-radius: 10px;
                border: 1px solid rgba(148,163,184,0.35);
                background: rgba(30,41,59,0.85);
                color: #f8fafc;
                font-size: 0.82rem;
                font-weight: 600;
                cursor: pointer;
                white-space: nowrap;
            }
            .zp-auth-nav-btn:hover { border-color: #3b82f6; background: rgba(37,99,235,0.22); }
            .zp-auth-nav-btn.signed-in { border-color: rgba(16,185,129,0.5); }
            .zp-auth-divider { border: none; border-top: 1px solid #334155; margin: 1.1rem 0; }
        `;
        document.head.appendChild(style);

        const modal = document.createElement('div');
        modal.id = 'zenithAuthModal';
        modal.className = 'zp-auth-backdrop';
        modal.innerHTML = `
            <div class="zp-auth-dialog" role="dialog" aria-modal="true" aria-labelledby="zpAuthTitle">
                <div class="zp-auth-header">
                    <h3 id="zpAuthTitle">Sign In to Zenith Pro AI</h3>
                    <button type="button" class="zp-auth-close" id="zpAuthCloseBtn" aria-label="Close">&times;</button>
                </div>
                <div class="zp-auth-body">
                    <div id="zpAuthAlert" class="zp-auth-alert"></div>
                    <div id="zpAuthGuestViews">
                        <div class="zp-auth-tabs">
                            <button type="button" class="zp-auth-tab active" data-auth-tab="login">Sign In</button>
                            <button type="button" class="zp-auth-tab" data-auth-tab="register">Create Account</button>
                        </div>

                        <form id="zpLoginForm">
                            <div class="zp-auth-field">
                                <label for="zpLoginEmail">Email</label>
                                <input type="email" id="zpLoginEmail" autocomplete="email" required placeholder="you@example.com">
                            </div>
                            <div class="zp-auth-field">
                                <label for="zpLoginPassword">Password</label>
                                <input type="password" id="zpLoginPassword" autocomplete="current-password" required placeholder="Enter your password">
                            </div>
                            <button type="submit" class="zp-auth-submit" id="zpLoginSubmit">Sign In</button>
                        </form>

                        <form id="zpRegisterForm" style="display:none;">
                            <div class="zp-auth-field">
                                <label for="zpRegName">Full Name</label>
                                <input type="text" id="zpRegName" autocomplete="name" required minlength="2" maxlength="100" placeholder="Your name">
                            </div>
                            <div class="zp-auth-field">
                                <label for="zpRegEmail">Email</label>
                                <input type="email" id="zpRegEmail" autocomplete="email" required placeholder="you@example.com">
                            </div>
                            <div class="zp-auth-field">
                                <label for="zpRegPassword">Password</label>
                                <input type="password" id="zpRegPassword" autocomplete="new-password" required minlength="8" maxlength="72" placeholder="Create a strong password">
                                <div class="zp-auth-hint">Minimum 8 characters with uppercase, lowercase, and a number.</div>
                            </div>
                            <button type="submit" class="zp-auth-submit" id="zpRegSubmit">Create Account</button>
                        </form>
                    </div>

                    <div id="zpAuthAccountView" style="display:none;">
                        <form id="zpProfileForm">
                            <div class="zp-auth-field">
                                <label for="zpProfName">Full Name</label>
                                <input type="text" id="zpProfName" required minlength="2" maxlength="100">
                            </div>
                            <div class="zp-auth-field">
                                <label for="zpProfEmail">Email</label>
                                <input type="email" id="zpProfEmail" required>
                            </div>
                            <button type="submit" class="zp-auth-submit" id="zpProfSubmit">Save Profile</button>
                        </form>

                        <hr class="zp-auth-divider">

                        <form id="zpPasswordForm">
                            <div class="zp-auth-field">
                                <label for="zpOldPwd">Current Password</label>
                                <input type="password" id="zpOldPwd" autocomplete="current-password" required>
                            </div>
                            <div class="zp-auth-field">
                                <label for="zpNewPwd">New Password</label>
                                <input type="password" id="zpNewPwd" autocomplete="new-password" required minlength="8" maxlength="72">
                                <div class="zp-auth-hint">Changing password revokes older sessions automatically.</div>
                            </div>
                            <button type="submit" class="zp-auth-submit" id="zpPwdSubmit">Change Password</button>
                        </form>

                        <button type="button" class="zp-auth-danger" id="zpLogoutBtn">
                            <i class="fa-solid fa-right-from-bracket"></i> Sign Out
                        </button>
                    </div>
                </div>
            </div>
        `;
        document.body.appendChild(modal);

        modal.addEventListener('click', (e) => {
            if (e.target === modal) closeModal();
        });
        document.getElementById('zpAuthCloseBtn').addEventListener('click', closeModal);
        modal.querySelectorAll('[data-auth-tab]').forEach(btn => {
            btn.addEventListener('click', () => switchTab(btn.dataset.authTab));
        });
        document.getElementById('zpLoginForm').addEventListener('submit', handleLoginSubmit);
        document.getElementById('zpRegisterForm').addEventListener('submit', handleRegisterSubmit);
        document.getElementById('zpProfileForm').addEventListener('submit', handleProfileSubmit);
        document.getElementById('zpPasswordForm').addEventListener('submit', handlePasswordSubmit);
        document.getElementById('zpLogoutBtn').addEventListener('click', logout);
    }

    function setAlert(message, type = 'error') {
        const alertEl = document.getElementById('zpAuthAlert');
        if (!alertEl) return;
        if (!message) {
            alertEl.textContent = '';
            alertEl.className = 'zp-auth-alert';
            return;
        }
        alertEl.textContent = message;
        alertEl.className = `zp-auth-alert show ${type}`;
    }

    function switchTab(mode) {
        const guestViews = document.getElementById('zpAuthGuestViews');
        const accountView = document.getElementById('zpAuthAccountView');
        const title = document.getElementById('zpAuthTitle');
        const loginForm = document.getElementById('zpLoginForm');
        const regForm = document.getElementById('zpRegisterForm');

        if (mode === 'account' && isAuthenticated()) {
            const user = getUser();
            guestViews.style.display = 'none';
            accountView.style.display = 'block';
            title.textContent = 'Account Settings';
            document.getElementById('zpProfName').value = user.name || '';
            document.getElementById('zpProfEmail').value = user.email || '';
            document.getElementById('zpOldPwd').value = '';
            document.getElementById('zpNewPwd').value = '';
            return;
        }

        accountView.style.display = 'none';
        guestViews.style.display = 'block';
        document.querySelectorAll('[data-auth-tab]').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.authTab === mode);
        });
        if (mode === 'register') {
            loginForm.style.display = 'none';
            regForm.style.display = 'block';
            title.textContent = 'Create Account';
        } else {
            loginForm.style.display = 'block';
            regForm.style.display = 'none';
            title.textContent = 'Sign In to Zenith Pro AI';
        }
    }

    function openModal(mode = null, message = '', alertType = 'info') {
        injectStylesAndModal();
        const targetMode = mode || (isAuthenticated() ? 'account' : 'login');
        switchTab(targetMode);
        setAlert(message, alertType);
        document.getElementById('zenithAuthModal').classList.add('open');
    }

    function closeModal() {
        const modal = document.getElementById('zenithAuthModal');
        if (modal) modal.classList.remove('open');
    }

    async function handleLoginSubmit(e) {
        e.preventDefault();
        const btn = document.getElementById('zpLoginSubmit');
        const email = document.getElementById('zpLoginEmail').value.trim();
        const password = document.getElementById('zpLoginPassword').value;
        btn.disabled = true;
        setAlert('');
        try {
            const res = await fetch('/auth/login', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ email, password })
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(extractErrorMessage(data, 'Sign in failed'));
            }
            saveSession(data.access_token, data.user);
            document.getElementById('zpLoginPassword').value = '';
            closeModal();
        } catch (err) {
            setAlert(err.message, 'error');
        } finally {
            btn.disabled = false;
        }
    }

    async function handleRegisterSubmit(e) {
        e.preventDefault();
        const btn = document.getElementById('zpRegSubmit');
        const name = document.getElementById('zpRegName').value.trim();
        const email = document.getElementById('zpRegEmail').value.trim();
        const password = document.getElementById('zpRegPassword').value;
        btn.disabled = true;
        setAlert('');
        try {
            const res = await fetch('/auth/register', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name, email, password })
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(extractErrorMessage(data, 'Registration failed'));
            }
            saveSession(data.access_token, data.user);
            document.getElementById('zpRegPassword').value = '';
            closeModal();
        } catch (err) {
            setAlert(err.message, 'error');
        } finally {
            btn.disabled = false;
        }
    }

    async function handleProfileSubmit(e) {
        e.preventDefault();
        const btn = document.getElementById('zpProfSubmit');
        const name = document.getElementById('zpProfName').value.trim();
        const email = document.getElementById('zpProfEmail').value.trim();
        btn.disabled = true;
        setAlert('');
        try {
            const res = await authFetch('/auth/me', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name, email })
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(extractErrorMessage(data, 'Failed to update profile'));
            }
            const updatedUser = { id: data.id, name: data.name, email: data.email };
            saveSession(data.access_token || getToken(), updatedUser);
            setAlert('Profile updated.', 'success');
        } catch (err) {
            setAlert(err.message, 'error');
        } finally {
            btn.disabled = false;
        }
    }

    async function handlePasswordSubmit(e) {
        e.preventDefault();
        const btn = document.getElementById('zpPwdSubmit');
        const old_password = document.getElementById('zpOldPwd').value;
        const new_password = document.getElementById('zpNewPwd').value;
        btn.disabled = true;
        setAlert('');
        try {
            const res = await authFetch('/auth/change-password', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ old_password, new_password })
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(extractErrorMessage(data, 'Failed to change password'));
            }
            if (data.access_token) {
                saveSession(data.access_token, getUser());
            }
            document.getElementById('zpOldPwd').value = '';
            document.getElementById('zpNewPwd').value = '';
            setAlert('Password updated and older sessions revoked.', 'success');
        } catch (err) {
            setAlert(err.message, 'error');
        } finally {
            btn.disabled = false;
        }
    }

    async function logout() {
        const token = getToken();
        try {
            if (token) {
                await fetch('/auth/logout', {
                    method: 'POST',
                    headers: { Authorization: `Bearer ${token}` }
                });
            }
        } catch (e) {
            console.warn('Server logout failed:', e);
        }
        clearSession();
        closeModal();
    }

    function renderNavControls() {
        const user = getUser();
        const slots = ['authNavSlot', 'authNavSlotMobile'];
        slots.forEach(id => {
            const slot = document.getElementById(id);
            if (!slot) return;
            slot.innerHTML = '';
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = `zp-auth-nav-btn${user ? ' signed-in' : ''}`;
            if (user) {
                const display = user.name ? user.name.split(' ')[0] : user.email;
                btn.innerHTML = `<i class="fa-solid fa-user-check"></i> <span>${escapeHtml(display)}</span>`;
                btn.title = `Signed in as ${user.email}`;
                btn.addEventListener('click', () => openModal('account'));
            } else {
                btn.innerHTML = `<i class="fa-solid fa-right-to-bracket"></i> <span>Sign In</span>`;
                btn.addEventListener('click', () => openModal('login'));
            }
            slot.appendChild(btn);
        });
    }

    async function checkSession() {
        const token = getToken();
        if (!token) {
            renderNavControls();
            return;
        }
        try {
            const res = await fetch('/auth/me', {
                headers: { Authorization: `Bearer ${token}` }
            });
            if (!res.ok) {
                clearSession();
                return;
            }
            const user = await res.json();
            saveSession(token, { id: user.id, name: user.name, email: user.email });
        } catch (e) {
            console.warn('Session check failed:', e);
            renderNavControls();
        }
    }

    window.auth = {
        getToken,
        getUser,
        isAuthenticated,
        authFetch,
        openModal,
        closeModal,
        logout,
        checkSession,
        escapeHtml,
        extractErrorMessage,
    };

    function init() {
        injectStylesAndModal();
        renderNavControls();
        checkSession();
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
