import React from 'react';
import {createRoot} from 'react-dom/client';
import {Theme} from '@astryxdesign/core/theme';
import '@astryxdesign/core/reset.css';
import '@astryxdesign/core/astryx.css';
import {imoexBriefingTheme} from './.generated/imoex-briefing';
import Dashboard from './dashboard';

createRoot(document.getElementById('root')!).render(
  <Theme theme={imoexBriefingTheme} mode="light">
    <Dashboard />
  </Theme>,
);
