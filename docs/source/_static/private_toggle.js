document.addEventListener('DOMContentLoaded', () => {
  const STORAGE_KEY = 'tcg-show-private';
  const body = document.body;

  const markPrivateBlocks = () => {
    const sigNames = document.querySelectorAll('.sig-name, .descname');
    sigNames.forEach((nameEl) => {
      const name = (nameEl.textContent || '').trim();
      if (!name.startsWith('_') || name.startsWith('__')) return;
      const dt = nameEl.closest('dt');
      if (dt) {
        dt.classList.add('tcg-private-block');
        const dd = dt.nextElementSibling;
        if (dd && dd.tagName && dd.tagName.toLowerCase() === 'dd') {
          dd.classList.add('tcg-private-block');
        }
      }
    });
  };

  const applyVisibility = (showPrivate) => {
    body.classList.toggle('tcg-hide-private', !showPrivate);
  };

  const createToggle = (initialState) => {
    const container =
      document.querySelector('.bd-header .navbar-end') ||
      document.querySelector('.bd-sidebar-primary .sidebar-header-items') ||
      document.body;

    const wrapper = document.createElement('div');
    wrapper.className = 'tcg-toggle-wrapper';

    const label = document.createElement('label');
    label.className = 'tcg-toggle-label';
    label.setAttribute('for', 'tcg-private-toggle');
    label.textContent = 'Show private members';

    const toggle = document.createElement('input');
    toggle.type = 'checkbox';
    toggle.id = 'tcg-private-toggle';
    toggle.checked = initialState;
    toggle.setAttribute('aria-label', 'Toggle private members visibility');

    toggle.addEventListener('change', () => {
      const show = toggle.checked;
      localStorage.setItem(STORAGE_KEY, String(show));
      applyVisibility(show);
    });

    wrapper.appendChild(toggle);
    wrapper.appendChild(label);

    if (container === document.body) {
      wrapper.classList.add('tcg-toggle-fixed');
      document.body.appendChild(wrapper);
    } else {
      container.prepend(wrapper);
    }
  };

  const initialShow =
    localStorage.getItem(STORAGE_KEY) === null
      ? true
      : localStorage.getItem(STORAGE_KEY) === 'true';

  markPrivateBlocks();
  applyVisibility(initialShow);
  createToggle(initialShow);
});
