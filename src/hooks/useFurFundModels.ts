import { useEffect, useState } from 'react'
import type { Models } from '../ml/types'

export function useFurFundModels() {
  const [models, setModels] = useState<Models>()
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    async function load<T>(name: string): Promise<T> {
      const res = await fetch('/models/' + name + '.json', { signal: controller.signal })
      if (!res.ok) throw new Error('Could not load ' + name)
      return res.json()
    }
    Promise.all([
      load<Models['m1']>('model1_urgency_gbdt'),
      load<Models['m2']>('model2_pawpularity_vision'),
      load<Models['m3']>('model3_antibot_guard'),
      load<Models['summary']>('summary_metrics'),
    ])
      .then(([m1, m2, m3, summary]) => {
        if (
          m1.features.length !== 40 ||
          m2.features_42.length !== 42 ||
          m3.features.length !== 12 ||
          !summary.unit_economics
        )
          throw new Error('Incompatible model files')
        if (!controller.signal.aborted) setModels({ m1, m2, m3, summary })
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setError('The model files could not be loaded. Check your connection and try again.')
      })
    return () => controller.abort()
  }, [attempt])
  return {
    models,
    error,
    retry: () => {
      setError('')
      setAttempt((n) => n + 1)
    },
  }
}
