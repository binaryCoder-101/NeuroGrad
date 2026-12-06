// Light/dark theme. index.html sets the initial .dark class before first paint
// (saved choice, else the OS preference); this module keeps it in sync after that.

const STORAGE_KEY = "neurograd-theme";

export const theme = $state({ dark: document.documentElement.classList.contains("dark") });

export function toggleTheme() {
  theme.dark = !theme.dark;
  document.documentElement.classList.toggle("dark", theme.dark);
  try {
    localStorage.setItem(STORAGE_KEY, theme.dark ? "dark" : "light");
  } catch {
    // Private browsing can block storage; the toggle still works for this visit.
  }
}
