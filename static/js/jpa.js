'use strict';

const zh = document.documentElement.lang === 'zh-CN';
const byId = id => document.getElementById(id);

function setupNavigation() {
  const menu = document.querySelector('.menu');
  const nav = byId('navigation');
  const sectionLinks = Array.from(nav.querySelectorAll('a'));
  const sections = sectionLinks.map(a => byId(a.hash.slice(1)));
  const language = document.querySelector('.language');
  const destination = language.getAttribute('href');
  const narrow = matchMedia('(max-width: 960px)');
  menu.hidden = false;
  function closeMenu(returnFocus = false) {
    menu.setAttribute('aria-expanded', 'false');
    if (returnFocus) menu.focus();
  }
  menu.addEventListener('click', () => {
    const open = menu.getAttribute('aria-expanded') === 'true';
    menu.setAttribute('aria-expanded', String(!open));
    if (!open) sectionLinks[0].focus({preventScroll: true});
  });
  nav.addEventListener('click', () => closeMenu());
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') closeMenu(true);
  });
  document.addEventListener('click', e => {
    if (!menu.contains(e.target) && !nav.contains(e.target)) closeMenu();
  });
  document.addEventListener('focusin', e => {
    if (!nav.contains(e.target) && !menu.contains(e.target)) closeMenu();
  });
  narrow.addEventListener('change', () => closeMenu());

  let scheduled = false;
  function update() {
    scheduled = false;
    const marker = window.innerHeight * .3;
    let current = -1;
    sections.forEach((item, i) => {
      if (item.getBoundingClientRect().top <= marker) current = i;
    });
    if (window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 3) {
      current = sections.length - 1;
    }
    sectionLinks.forEach((link, i) => {
      if (i === current) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
    language.setAttribute('href', destination + (current < 0 ? '' : sectionLinks[current].hash));
  }
  function requestUpdate() {
    if (!scheduled) requestAnimationFrame(update);
    scheduled = true;
  }
  window.addEventListener('scroll', requestUpdate, {passive: true});
  window.addEventListener('resize', requestUpdate);
  window.addEventListener('load', requestUpdate);
  update();
}

function setupComparison() {
  const figure = document.querySelector('.demo');
  const split = figure.querySelector('.split');
  const range = figure.querySelector('.divider');
  const group = figure.querySelector('.choices');
  const options = group.querySelectorAll('button');
  const left = figure.querySelector('.left');
  const right = figure.querySelector('.right');
  const description = figure.querySelector('[data-description]');

  function showPosition() {
    const value = Number(range.value);
    const width = split.clientWidth;
    split.style.setProperty('--split', value + '%');
    left.setAttribute('aria-hidden', String(width * value / 100 < left.offsetWidth + 25));
    right.setAttribute('aria-hidden', String(width * (100 - value) / 100 < right.offsetWidth + 25));
    range.setAttribute('aria-valuetext', left.textContent + ' ' + value + '%, ' +
      right.textContent + ' ' + (100 - value) + '%');
  }

  function selectScene(button) {
    const scene = button.dataset;
    figure.dataset.example = scene.scene;
    options.forEach(option => option.setAttribute('aria-pressed', String(option === button)));
    split.querySelector('.before').setAttribute('viewBox', scene.before);
    split.querySelector('.after').setAttribute('viewBox', scene.after);
    left.textContent = scene.left;
    right.textContent = scene.right;
    description.textContent = scene.left + ' → ' + scene.right;
    // The impact in the car example appears near the left edge of the second panel.
    range.value = scene.scene === 'car' ? '29' : '50';
    showPosition();
  }
  range.hidden = false;
  group.hidden = false;
  options.forEach(button => button.addEventListener('click', () => selectScene(button)));
  range.addEventListener('input', showPosition);
  window.addEventListener('resize', showPosition);
  if (document.fonts) document.fonts.ready.then(showPosition);
  showPosition();
}

function setupClipboard() {
  document.querySelectorAll('[data-copy]').forEach(button => {
    const label = button.querySelector('span');
    const original = label.textContent;
    const code = byId(button.dataset.copy);
    let timer;
    button.hidden = false;
    button.addEventListener('click', async () => {
      clearTimeout(timer);
      let copied = false;
      try {
        await navigator.clipboard.writeText(code.textContent);
        copied = true;
      } catch {
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(code);
        selection.removeAllRanges();
        selection.addRange(range);
        try { copied = document.execCommand('copy'); } catch { /* keep the text selected */ }
        if (copied) selection.removeAllRanges();
      }
      const success = zh ? '已复制' : 'Copied';
      const fallback = zh ? '已选中，请手动复制' : 'Selected — copy manually';
      label.textContent = copied ? success : fallback;
      byId('announce').textContent = label.textContent;
      button.classList.toggle('copied', copied);
      timer = setTimeout(() => {
        label.textContent = original;
        button.classList.remove('copied');
        byId('announce').textContent = '';
      }, 2400);
    });
  });
}

function setupViewer() {
  const viewer = byId('viewer');
  if (typeof viewer.showModal !== 'function') return;
  const canvas = viewer.querySelector('.canvas');
  const zoomIn = viewer.querySelector('[data-zoom=in]');
  const zoomOut = viewer.querySelector('[data-zoom=out]');
  const fit = viewer.querySelector('[data-zoom=fit]');
  const picture = new Image();
  picture.draggable = false;
  let width, height, factor = 1;
  let pointer;

  function resize(scale) {
    const x = (canvas.scrollLeft + canvas.clientWidth / 2) / Math.max(picture.clientWidth, canvas.clientWidth);
    const y = (canvas.scrollTop + canvas.clientHeight / 2) / Math.max(picture.clientHeight, canvas.clientHeight);
    factor = Math.min(10, Math.max(1, scale));
    const fitWidth = Math.min(canvas.clientWidth, canvas.clientHeight * width / height);
    picture.style.width = Math.floor(fitWidth * factor) + 'px';
    canvas.scrollLeft = x * picture.clientWidth - canvas.clientWidth / 2;
    canvas.scrollTop = y * picture.clientHeight - canvas.clientHeight / 2;
    canvas.toggleAttribute('data-overflow', factor > 1);
    zoomOut.disabled = factor <= 1;
    zoomIn.disabled = factor >= 10;
  }
  for (const link of document.querySelectorAll('[data-figure]')) {
    link.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const img = link.querySelector('img');
      width = Number(img.getAttribute('width'));
      height = Number(img.getAttribute('height'));
      byId('viewer-title').textContent = link.dataset.figure;
      viewer.querySelector('.full').href = link.href;
      picture.alt = img.alt;
      picture.width = width;
      picture.height = height;
      picture.src = link.href;
      canvas.replaceChildren(picture);
      viewer.showModal();
      resize(1);
    });
  }
  zoomIn.addEventListener('click', () => resize(factor * 1.6));
  zoomOut.addEventListener('click', () => resize(factor / 1.6));
  fit.addEventListener('click', () => resize(1));
  window.addEventListener('resize', () => { if (viewer.open) resize(factor); });
  viewer.addEventListener('click', event => { if (event.target === viewer) viewer.close(); });
  viewer.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === '+' || e.key === '=') zoomIn.click();
    if (e.key === '-') zoomOut.click();
    if (e.key === '0') fit.click();
  });
  viewer.addEventListener('close', () => {
    canvas.replaceChildren();
    picture.removeAttribute('src');
    canvas.classList.remove('dragging');
    pointer = null;
  });
  canvas.addEventListener('pointerdown', event => {
    if (factor <= 1 || event.pointerType !== 'mouse' || event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    pointer = {x: event.clientX + canvas.scrollLeft, y: event.clientY + canvas.scrollTop};
    canvas.classList.add('dragging');
  });
  canvas.addEventListener('pointermove', event => {
    if (!pointer) return;
    canvas.scrollLeft = pointer.x - event.clientX;
    canvas.scrollTop = pointer.y - event.clientY;
  });
  canvas.addEventListener('lostpointercapture', () => {
    pointer = null;
    canvas.classList.remove('dragging');
  });
}

setupNavigation();
setupComparison();
setupClipboard();
setupViewer();
