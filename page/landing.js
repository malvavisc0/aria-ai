const theme = document.getElementById('theme-button');
const root = document.documentElement;

function updateThemeLabel() {
    const next = root.dataset.theme === 'light' ? 'dark' : 'light';
    theme.setAttribute('aria-label', `Switch to ${next} mode`);
}

theme.hidden = false;
updateThemeLabel();
const themedAssets = Array.from(document.querySelectorAll('[data-light]'));
for (const asset of themedAssets) {
    if (asset.tagName === 'SOURCE') {
        asset.dataset.dark = asset.getAttribute('srcset');
    } else if (asset.tagName === 'IMG') {
        asset.dataset.dark = asset.getAttribute('src');
        if (asset.dataset.lightAlt) asset.dataset.darkAlt = asset.alt;
    } else {
        asset.dataset.dark = asset.getAttribute('href');
    }
}

function applyThemeAssets() {
    const light = root.dataset.theme === 'light';
    for (const asset of themedAssets) {
        const url = light ? asset.dataset.light : asset.dataset.dark;
        if (asset.tagName === 'SOURCE') {
            if (asset.getAttribute('srcset') !== url) asset.setAttribute('srcset', url);
        } else if (asset.tagName === 'IMG') {
            if (asset.getAttribute('src') !== url) asset.setAttribute('src', url);
            if (asset.dataset.lightAlt) asset.alt = light ? asset.dataset.lightAlt : asset.dataset.darkAlt;
        } else if (asset.getAttribute('href') !== url) {
            asset.setAttribute('href', url);
        }
    }
}

applyThemeAssets();

theme.addEventListener('click', () => {
    root.dataset.theme = root.dataset.theme === 'light' ? 'dark' : 'light';
    updateThemeLabel();
    applyThemeAssets();
    try {
        localStorage.setItem('aria-theme', root.dataset.theme);
    } catch { /* The theme still works without storage. */ }
});

const menu = document.getElementById('menu-button');
const nav = document.getElementById('site-nav');

function setMenu(open) {
    nav.classList.toggle('is-open', open);
    menu.setAttribute('aria-expanded', String(open));
}

menu.hidden = false;
nav.classList.add('is-disclosed');
menu.addEventListener('click', () => {
    const open = menu.getAttribute('aria-expanded') === 'false';
    setMenu(open);
    if (open) nav.querySelector('a').focus({ preventScroll: true });
});
nav.addEventListener('click', (event) => {
    if (event.target.closest('a')) setMenu(false);
});
menu.closest('header').addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
        setMenu(false);
        menu.focus();
    }
});
matchMedia('(max-width: 960px)').addEventListener('change', () => setMenu(false));

function setupTabs(container, controls, desktopVertical) {
    const list = controls.querySelector('[role="tablist"]');
    const tabs = Array.from(list.querySelectorAll('[role="tab"]'));

    function select(selected) {
        for (const tab of tabs) {
            const active = tab === selected;
            const panel = document.getElementById(tab.getAttribute('aria-controls'));
            tab.setAttribute('aria-selected', String(active));
            tab.tabIndex = active ? 0 : -1;
            panel.hidden = !active;
            panel.tabIndex = 0;
        }
    }

    if (desktopVertical) {
        const desktop = matchMedia('(width > 900px)');
        const updateOrientation = () => list.setAttribute('aria-orientation', desktop.matches ? 'vertical' : 'horizontal');
        updateOrientation();
        desktop.addEventListener('change', updateOrientation);
    }

    list.addEventListener('click', (event) => {
        const tab = event.target.closest('[role="tab"]');
        if (tab) select(tab);
    });
    list.addEventListener('keydown', (event) => {
        const index = tabs.indexOf(event.target);
        if (index === -1) return;

        const vertical = list.getAttribute('aria-orientation') === 'vertical';
        let next;
        if (event.key === (vertical ? 'ArrowDown' : 'ArrowRight')) next = (index + 1) % tabs.length;
        if (event.key === (vertical ? 'ArrowUp' : 'ArrowLeft')) next = (index - 1 + tabs.length) % tabs.length;
        if (event.key === 'Home') next = 0;
        if (event.key === 'End') next = tabs.length - 1;
        if (next === undefined) return;

        event.preventDefault();
        select(tabs[next]);
        tabs[next].focus();
    });

    select(list.querySelector('[aria-selected="true"]'));
    container.classList.add('is-tabbed');
    controls.hidden = false;
}

const gallery = document.getElementById('gallery');
setupTabs(gallery, gallery.querySelector('.gallery-rail'), true);

const install = document.getElementById('install-shell');
setupTabs(install, install.querySelector('.install-toolbar'), false);

const feedback = document.getElementById('copy-feedback');
let feedbackTimer;
document.getElementById('copy-install').addEventListener('click', async () => {
    const code = install.querySelector('[role="tabpanel"]:not([hidden]) code');
    clearTimeout(feedbackTimer);
    feedback.textContent = '';
    try {
        await navigator.clipboard.writeText(code.textContent);
        feedback.textContent = 'Copied to clipboard.';
        feedbackTimer = setTimeout(() => { feedback.textContent = ''; }, 3000);
    } catch {
        const range = document.createRange();
        range.selectNodeContents(code);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        feedback.textContent = 'Copy the selected commands manually.';
    }
});

const lightbox = document.getElementById('lightbox');
const lightboxStage = document.getElementById('lightbox-stage');
const lightboxCaption = document.getElementById('lightbox-caption');
const lightboxOriginal = document.getElementById('lightbox-original');

document.querySelectorAll('[data-preview]').forEach((link) => {
    link.addEventListener('click', (event) => {
        if (!lightbox.showModal || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();

        const thumbnail = (link.closest('.gallery-pane') || link).querySelector('img');
        const image = new Image();
        image.alt = thumbnail.alt;
        image.src = thumbnail.currentSrc || link.href;
        lightboxStage.replaceChildren(image);
        lightboxCaption.textContent = link.dataset.caption;
        lightboxOriginal.href = image.src;
        lightbox.showModal();
    });
});

lightbox.addEventListener('click', (event) => {
    if (event.target === lightbox) lightbox.close();
});
