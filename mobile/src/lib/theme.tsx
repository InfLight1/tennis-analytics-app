// The Court look (DESIGN.md) for the app's native parts, in light and dark.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import { Appearance, useColorScheme } from 'react-native';
import { store } from './store';

export const palettes = {
  light: {
    page: '#F9F5EB', tile: '#FFFDF8', tile2: '#EFF0E6', line: '#DDE1D2', line2: '#BBCEC1',
    ink: '#032D20', ink2: '#40584D', ink3: '#55685E',
    ball: '#D9ED83', ballInk: '#032D20', ballSoft: '#EBF4DB',
    lost: '#C2412F', lostSoft: '#FBE5E1',
    night: '#003B29', night2: '#00583C', onNight: '#FFFDF8', onNight2: '#CDE1D4',
  },
  dark: {
    page: '#071B15', tile: '#102C23', tile2: '#18392E', line: '#27483D', line2: '#507467',
    ink: '#F9F5EB', ink2: '#C5D7CE', ink3: '#A5BEB0',
    ball: '#D9ED83', ballInk: '#032D20', ballSoft: '#254834',
    lost: '#F2836F', lostSoft: '#3A221E',
    night: '#003326', night2: '#00583C', onNight: '#FFFDF8', onNight2: '#CDE1D4',
  },
};
export type Colors = typeof palettes.light;

// The drawn night court (tokens.css --court-*), the same in light and dark: it is the brand scene.
export const court = { deep: '#0A1410', out: '#003B29', inn: '#007348', line: '#F9F5EB' };

// Fonts, option C (Rudra, Nov 4): Newsreader big titles, Apple's font for the rest, scoreboard numbers.
export const fonts = {
  title: 'Newsreader_400Regular',
  board: 'BarlowCondensed_700Bold',
};
export const radius = { tile: 18, box: 12, pill: 999 };

export type Appearance_ = 'auto' | 'light' | 'dark';
export type Scheme = 'light' | 'dark';
const KEY = 'appearance';

export function schemeFor(choice: Appearance_, phone: Scheme): Scheme {
  return choice === 'auto' ? phone : choice;
}

type Theme = { colors: Colors; scheme: Scheme; choice: Appearance_; setChoice: (c: Appearance_) => void };
const ThemeContext = createContext<Theme | null>(null);

export function ThemeProvider({ children }: { children: ReactNode }) {
  const phone: Scheme = useColorScheme() === 'dark' ? 'dark' : 'light';
  const [choice, setChoiceState] = useState<Appearance_>('auto');

  useEffect(() => {
    store.get(KEY).then((saved) => {
      if (saved === 'light' || saved === 'dark') {
        setChoiceState(saved);
        Appearance.setColorScheme(saved);
      }
    });
  }, []);

  const setChoice = useCallback((c: Appearance_) => {
    setChoiceState(c);
    Appearance.setColorScheme(c === 'auto' ? 'unspecified' : c);
    store.set(KEY, c);
  }, []);

  const value = useMemo(() => {
    const scheme = schemeFor(choice, phone);
    return { colors: palettes[scheme], scheme, choice, setChoice };
  }, [choice, phone, setChoice]);

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): Theme {
  const t = useContext(ThemeContext);
  if (!t) throw new Error('useTheme needs ThemeProvider');
  return t;
}
