import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.jsx';
import './App.css';
import './theme.css';

const storedTheme = (
  window.localStorage.getItem('thyroidxagent.online.theme')
  || window.localStorage.getItem('thyrgagent.online.theme')
);
document.documentElement.dataset.theme = storedTheme === 'dark' ? 'dark' : 'light';

createRoot(document.getElementById('root')).render(<App />);
