// Matches on their way to a report: on the Record tab, and floating over the Dashboard.
import { useRouter } from 'expo-router';
import { useState } from 'react';
import { Pressable, Text, View } from 'react-native';
import { sendLine, sendShare, useSends, type Tracked } from '@/lib/sends';
import { radius, useTheme } from '@/lib/theme';
import { Body, Label } from './ui';

function Action({ label, strong, onPress }: { label: string; strong?: boolean; onPress: () => void }) {
  const { colors } = useTheme();
  return (
    <Pressable accessibilityRole="button" onPress={onPress} hitSlop={8} style={{ minHeight: 32, justifyContent: 'center' }}>
      <Text style={{ fontSize: 14, fontWeight: '600', color: strong ? colors.ink : colors.ink2 }}>{label}</Text>
    </Pressable>
  );
}

function Card({ send, onDismiss, onRetry }: { send: Tracked; onDismiss: () => void; onRetry: () => Promise<void> }) {
  const { colors } = useTheme();
  const router = useRouter();
  const [retrying, setRetrying] = useState(false);
  const retry = () => { setRetrying(true); onRetry().finally(() => setRetrying(false)); };
  const stuck = send.phase === 'failed' || !!send.serverProblem;
  const moving = send.phase === 'sending' || send.phase === 'finishing';
  const line = send.reportReady ? 'Your report is ready.' : send.serverProblem || sendLine(send);
  const open = () => { router.push({ pathname: '/report', params: { job: send.jobId } }); onDismiss(); };

  return (
    <Pressable
      accessibilityRole={send.reportReady ? 'button' : undefined}
      disabled={!send.reportReady}
      onPress={open}
      style={{ backgroundColor: colors.tile, borderColor: colors.line, borderWidth: 1, borderRadius: radius.box, padding: 12, gap: 6 }}
    >
      <Label color={colors.ink}>{send.title}</Label>
      <Body small muted={!stuck} color={stuck ? colors.lost : undefined}>{line}</Body>
      {moving && (
        <View accessibilityRole="progressbar" accessibilityValue={{ min: 0, max: 100, now: Math.round(sendShare(send) * 100) }} style={{ height: 6, borderRadius: 3, backgroundColor: colors.tile2, overflow: 'hidden' }}>
          <View style={{ height: 6, width: `${Math.round(sendShare(send) * 100)}%`, backgroundColor: colors.ball }} />
        </View>
      )}
      {(stuck || send.reportReady) && (
        <View style={{ flexDirection: 'row', gap: 20 }}>
          {send.canRetry && !retrying && <Action label="Try again" strong onPress={retry} />}
          <Action label="Dismiss" onPress={onDismiss} />
        </View>
      )}
    </Pressable>
  );
}

export function SendingList({ floating }: { floating?: boolean }) {
  const { sends, dismiss, retry } = useSends();
  if (!sends.length) return null;
  return (
    <View pointerEvents="box-none" style={floating ? { position: 'absolute', left: 12, right: 12, bottom: 12, gap: 8 } : { gap: 8 }}>
      {sends.map((s) => <Card key={s.jobId} send={s} onDismiss={() => dismiss(s.jobId)} onRetry={() => retry(s.jobId)} />)}
    </View>
  );
}
