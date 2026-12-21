import { useRouter } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { Image, KeyboardAvoidingView, Pressable, ScrollView, Text, useWindowDimensions, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { BallIcon } from '@/components/icons';
import { Body, Button, Field, Label, Row, Segments, Title } from '@/components/ui';
import { useVersionLine } from '@/lib/appUpdates';
import { useAuth, type SignUp } from '@/lib/auth';
import { codeProblem, passwordProblem, usernameProblem } from '@/lib/signupRules';
import { store } from '@/lib/store';
import { fonts, radius, useTheme } from '@/lib/theme';

type Mode = 'login' | 'signup';
type Who = 'join' | 'solo' | 'coach';
type Kind = SignUp['kind'];

const MODES: { value: Mode; label: string }[] = [
  { value: 'login', label: 'Log in' },
  { value: 'signup', label: 'Sign up' },
];
const WHO: { value: Who; title: string; line: string }[] = [
  { value: 'join', title: 'Player on a team', line: 'I have a team code from my coach.' },
  { value: 'solo', title: 'Player on my own', line: 'No team yet. I can join one later.' },
  { value: 'coach', title: 'Coach', line: 'Start a team and get a code for players.' },
];
const ACTION: Record<Kind, string> = { signin: 'Log in', join: 'Sign up and join team', solo: 'Sign up', coach: 'Sign up and create team' };
const CLOSED_TEST = "Advantage AI is in a closed test, so you'll need the passcode you were given.";


export default function SignIn() {
  const { colors, scheme } = useTheme();
  const { enter } = useAuth();
  const router = useRouter();
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  const version = useVersionLine();
  const [mode, setMode] = useState<Mode>('signup');
  const [who, setWho] = useState<Who>('join');
  const [f, setF] = useState({ username: '', password: '', code: '', name: '', email: '', passcode: '', team_name: '' });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const set = (key: keyof typeof f) => (value: string) => setF((old) => ({ ...old, [key]: value }));
  const kind: Kind = mode === 'login' ? 'signin' : who;
  const switchTo = (m: Mode) => { setMode(m); setError(''); };
  const fresh = kind !== 'signin';

  // A phone that has signed in before opens on Log in; a new one on Sign up.
  useEffect(() => { store.get('known').then((k) => { if (k) setMode('login'); }); }, []);

  const submit = async () => {
    setBusy(true);
    setError('');
    try {
      await enter(formFor(kind, f));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong.');
    } finally {
      setBusy(false);
    }
  };

  const bannerWidth = Math.min(width - 32, 500);

  return (
    <KeyboardAvoidingView behavior="padding" style={{ flex: 1, backgroundColor: colors.page }}>
      <StatusBar style={scheme === 'dark' ? 'light' : 'dark'} />
      <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={{ alignItems: 'center', paddingTop: insets.top + 12, paddingBottom: insets.bottom + 24 }}>
        <View style={{ width: bannerWidth, gap: 16 }}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 7 }}>
            <BallIcon size={29} />
            <Title size={28}>Advantage AI</Title>
          </View>
          <View style={{ borderRadius: radius.tile, overflow: 'hidden', backgroundColor: colors.night }}>
            <Image source={require('../../assets/racket.jpg')} resizeMode="cover" style={{ width: bannerWidth, height: bannerWidth / 1.8 }} />
            <View style={{ position: 'absolute', top: 0, bottom: 0, left: 18, justifyContent: 'center', width: '42%' }}>
              <Text maxFontSizeMultiplier={1.1} style={{ color: colors.onNight, fontFamily: fonts.title, fontSize: bannerWidth * 0.084, lineHeight: bannerWidth * 0.088, letterSpacing: -1.2 }}>Turn match{'\n'}data into{'\n'}match wins.</Text>
            </View>
          </View>
        </View>
        <View style={{ width: bannerWidth, marginTop: 16, padding: 18, gap: 14, backgroundColor: colors.tile, borderColor: colors.line, borderWidth: 1, borderRadius: radius.tile }}>
          <Segments label="Log in or sign up" options={MODES} value={mode} onChange={switchTo} />

          <View style={{ gap: 4, marginTop: 4 }}>
            <Title size={30}>{mode === 'login' ? 'Welcome back' : 'Create your account'}</Title>
            <Body muted>{mode === 'login' ? 'Log in to your account.' : 'New to Advantage AI? Pick who you are.'}</Body>
          </View>

          {mode === 'signup' && (
            <View accessibilityRole="radiogroup" accessibilityLabel="Who is signing up" style={{ gap: 8 }}>
              {WHO.map((o) => <Choice key={o.value} title={o.title} line={o.line} on={who === o.value} onPress={() => { setWho(o.value); setError(''); }} />)}
            </View>
          )}

          {kind === 'join' && <Field label="Team code" hint="6 letters, from your coach" value={f.code} onChangeText={(v) => set('code')(v.toUpperCase())} problem={codeProblem(f.code)} autoCapitalize="characters" maxLength={6} autoCorrect={false} />}
          {kind === 'coach' && <Field label="Team name" placeholder="e.g. Varsity Boys" value={f.team_name} onChangeText={set('team_name')} maxLength={60} />}
          {kind !== 'signin' && <Field label="Your name" hint={kind === 'solo' ? 'use this name when you film' : undefined} value={f.name} onChangeText={set('name')} maxLength={40} textContentType="name" autoComplete="name" />}
          <Field label="Username" hint={fresh ? '3-24 letters or numbers' : undefined} problem={fresh ? usernameProblem(f.username) : null} value={f.username} onChangeText={set('username')} autoCapitalize="none" autoCorrect={false} textContentType="username" autoComplete="username" />
          <Field label="Password" hint={fresh ? 'at least 8 characters' : undefined} problem={fresh ? passwordProblem(f.password) : null} value={f.password} onChangeText={set('password')} secureTextEntry textContentType={kind === 'signin' ? 'password' : 'newPassword'} autoComplete={kind === 'signin' ? 'current-password' : 'new-password'} />
          {kind === 'solo' && <Field label="Email" hint="optional, for password resets" value={f.email} onChangeText={set('email')} keyboardType="email-address" autoCapitalize="none" autoComplete="email" maxLength={120} />}
          {(kind === 'solo' || kind === 'coach') && (
            <>
              <Field label="Passcode" value={f.passcode} onChangeText={set('passcode')} secureTextEntry autoCapitalize="none" />
              <Body muted small>{CLOSED_TEST}</Body>
            </>
          )}

          {!!error && <View accessibilityLiveRegion="polite"><Body color={colors.lost}>{error}</Body></View>}
          <Button title={ACTION[kind]} onPress={submit} busy={busy} />
          {mode === 'login' && <Body muted small>Forgot your password? Your coach can set a new one for you.</Body>}
          <Pressable accessibilityRole="button" onPress={() => switchTo(mode === 'login' ? 'signup' : 'login')} style={({ pressed }) => ({ minHeight: 44, justifyContent: 'center', opacity: pressed ? 0.6 : 1 })}>
            <Text style={{ fontSize: 16, color: colors.ink2, textAlign: 'center' }}>
              {mode === 'login' ? 'New here? ' : 'Already have an account? '}
              <Text style={{ fontWeight: '600', color: colors.ink, textDecorationLine: 'underline' }}>{mode === 'login' ? 'Sign up' : 'Log in'}</Text>
            </Text>
          </Pressable>
        </View>

        <View style={{ paddingHorizontal: 24, marginTop: 8 }}>
          <Row title="See an example report" onPress={() => router.push('/sign-in-example')} />
          <Body muted small>{version}</Body>
        </View>
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

function Choice({ title, line, on, onPress }: { title: string; line: string; on: boolean; onPress: () => void }) {
  const { colors } = useTheme();
  return (
    <Pressable accessibilityRole="radio" accessibilityState={{ checked: on }} accessibilityLabel={`${title}. ${line}`} onPress={onPress}
      style={({ pressed }) => ({
        flexDirection: 'row', alignItems: 'center', gap: 12, padding: 14, minHeight: 64, borderRadius: radius.box, borderWidth: on ? 2 : 1,
        borderColor: on ? colors.ink : colors.line2, backgroundColor: on ? colors.ballSoft : colors.tile2, transform: [{ scale: pressed ? 0.98 : 1 }],
      })}>
      <View style={{ width: 22, height: 22, borderRadius: 11, borderWidth: 2, borderColor: on ? colors.ink : colors.line2, alignItems: 'center', justifyContent: 'center' }}>
        {on && <View style={{ width: 10, height: 10, borderRadius: 5, backgroundColor: colors.ink }} />}
      </View>
      <View style={{ flex: 1, gap: 2 }}>
        <Label color={colors.ink}>{title}</Label>
        <Body muted small>{line}</Body>
      </View>
    </Pressable>
  );
}

type Form = { username: string; password: string; code: string; name: string; email: string; passcode: string; team_name: string };

function formFor(kind: Kind, f: Form): SignUp {
  const { username, password, code, name, email, passcode, team_name } = f;
  if (kind === 'join') return { kind, code, name, username, password };
  if (kind === 'solo') return { kind, name, username, password, email, passcode };
  if (kind === 'coach') return { kind, team_name, name, username, password, passcode };
  return { kind, username, password };
}
