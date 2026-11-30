import React, { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ShieldCheck, Search, RotateCcw, MessageSquare, Activity, Sparkles } from 'lucide-react'
import './styles.css'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8001'
const examples = ['You are amazing!', 'Nobody likes you.', 'Go away, idiot.', 'Congratulations on your achievement!']

function App() {
  const [message, setMessage] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [history, setHistory] = useState([])

  async function detect() {
    if (!message.trim()) { setError('Enter a message to analyze.'); return }
    setLoading(true); setError('')
    try {
      const response = await fetch(`${API_URL}/api/predict`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ message }) })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Unable to analyze this message.')
      setResult(data)
      setHistory((items) => [{ message, prediction: data.prediction, confidence: data.confidence }, ...items].slice(0, 5))
    } catch (e) { setError(e.message) } finally { setLoading(false) }
  }

  function reset() { setMessage(''); setResult(null); setError('') }

  return <main className="shell">
    <header className="topbar"><div className="brand"><span className="brand-icon"><ShieldCheck size={22}/></span><span>SafeSpeak</span></div><span className="status"><i/> MODEL ONLINE</span></header>
    <section className="hero"><div className="eyebrow"><Sparkles size={15}/> AI-POWERED MODERATION</div><h1>Make every message<br/><em>a little safer.</em></h1><p>Check a message for cyberbullying signals before it reaches someone. Clear, private, and designed to support thoughtful communication.</p></section>
    <section className="workspace">
      <div className="panel composer"><div className="panel-head"><div><span className="step">01</span><h2>Write a message</h2></div><button className="ghost" onClick={reset}><RotateCcw size={15}/> Clear</button></div>
        <textarea value={message} onChange={e => { setMessage(e.target.value); setError('') }} placeholder="Paste or type your message here…" maxLength={5000}/><div className="composer-foot"><span>{message.length} / 5,000 characters</span><button className="detect" onClick={detect} disabled={loading}><Search size={18}/>{loading ? 'Checking…' : 'Check message'}</button></div>
        {error && <div className="error">{error}</div>}
        <div className="examples"><span>Try an example</span>{examples.map(ex => <button key={ex} onClick={() => setMessage(ex)}>{ex}</button>)}</div>
      </div>
      <div className="panel result-panel"><div className="panel-head"><div><span className="step">02</span><h2>Safety check</h2></div><Activity size={19} className="muted"/></div>
        {!result ? <div className="empty"><div className="empty-icon"><MessageSquare size={26}/></div><strong>Your result will appear here</strong><span>We’ll show the prediction and confidence<br/>once you check a message.</span></div> : <Result result={result}/>}</div>
    </section>
    {history.length > 0 && <section className="history"><h2>Recent checks</h2>{history.map((item, i) => <div className="history-row" key={i}><span className="history-message">{item.message}</span><span className={item.prediction === 'Cyberbullying' ? 'pill danger' : 'pill safe'}>{item.prediction}</span><span className="confidence">{item.confidence}%</span></div>)}</section>}
    <footer>SafeSpeak uses a regularized TF-IDF + Logistic Regression model. Results are guidance, not a substitute for human judgment.</footer>
  </main>
}

function Result({ result }) { const flagged = result.label === 1; return <div className="result"><div className={`result-banner ${flagged ? 'flagged' : 'clear'}`}><div className="result-mark">{flagged ? '!' : '✓'}</div><div><span className="result-kicker">ANALYSIS COMPLETE</span><h3>{flagged ? 'Cyberbullying detected' : 'Looks safe to share'}</h3></div></div><div className="score"><div><span>Confidence</span><strong>{result.confidence}%</strong></div><div className="bar"><i style={{ width: `${result.confidence}%` }}/></div></div><div className="probabilities"><div><span><i className="dot neutral"/> Not cyberbullying</span><b>{result.probabilities.not_cyberbullying}%</b></div><div><span><i className="dot alert"/> Cyberbullying</span><b>{result.probabilities.cyberbullying}%</b></div></div><div className="stats"><div><span>Characters</span><b>{result.characters}</b></div><div><span>Words</span><b>{result.words}</b></div><div><span>Decision</span><b>{flagged ? 'Review' : 'Clear'}</b></div></div></div> }

createRoot(document.getElementById('root')).render(<App />)
