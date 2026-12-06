"""Black mode switch shown in the top bar of every page.

Streamlit has no Python call to change the theme. Its own settings menu saves the
choice in the browser under "stActiveTheme-<path>-v2" and reads it on page load,
so this switch writes the same entry for every page and reloads. If a future
Streamlit release renames that entry, the switch stops having an effect but
nothing breaks.
"""
import streamlit as st

_HTML = """<button type="button" role="switch" class="mode"><span class="track"><span class="knob"></span></span><span class="label">Black mode</span></button>"""

_CSS = """
.mode { display: inline-flex; align-items: center; gap: 9px; height: 34px; padding: 0 14px 0 8px;
  border-radius: 999px; border: 1px solid var(--st-border-color); cursor: pointer;
  background: var(--st-secondary-background-color); color: var(--st-text-color);
  font: 500 13px/1 var(--st-font); }
.mode:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 2px; }
.track { position: relative; width: 34px; height: 20px; border-radius: 999px; background: #0b0d0c;
  transition: background-color 200ms ease-out; }
.knob { position: absolute; top: 3px; left: 3px; width: 14px; height: 14px; border-radius: 50%;
  background: #f7f3e8; transition: transform 200ms cubic-bezier(0.23, 1, 0.32, 1); }
.mode[aria-checked="true"] .track { background: #bfff2e; }
.mode[aria-checked="true"] .knob { background: #0b0d0c; transform: translateX(14px); }
@media (prefers-reduced-motion: reduce) { .track, .knob { transition: none; } }
"""

_JS = """
export default function (component) {
  const { data, parentElement } = component
  const button = parentElement.querySelector(".mode")
  if (!button) return
  const dark = Boolean(data && data.dark)
  button.setAttribute("aria-checked", String(dark))
  button.onclick = () => {
    const value = JSON.stringify(dark ? "Light" : "Dark")
    const paths = new Set([...(data.paths || []), window.location.pathname])
    for (const path of paths) window.localStorage.setItem(`stActiveTheme-${path}-v2`, value)
    window.location.reload()
  }
}
"""

_SWITCH = st.components.v2.component("webagent_shield_black_mode", html=_HTML, css=_CSS, js=_JS)


def black_mode_switch(page_paths: list[str]) -> None:
    theme = getattr(st.context, "theme", None)
    dark = getattr(theme, "type", None) == "dark"
    paths = sorted({"/", *page_paths})
    _SWITCH(data={"dark": dark, "paths": paths}, key="theme_mode", width="content")
