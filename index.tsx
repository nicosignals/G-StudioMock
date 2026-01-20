
import React, { useState, useEffect, useRef, useCallback } from 'react';
import { createRoot } from 'react-dom/client';
import { 
  GoogleGenAI, 
  Type, 
  Modality, 
  GenerateContentResponse,
  LiveServerMessage
} from "@google/genai";
import { 
  MessageSquare, 
  Image as ImageIcon, 
  Video, 
  Mic, 
  Search, 
  MapPin, 
  Layers, 
  Settings, 
  Send, 
  Plus, 
  Download,
  Loader2,
  Trash2,
  X,
  Play,
  Key
} from 'lucide-react';

// --- Types & Constants ---
type Tool = 'chat' | 'images' | 'videos' | 'live' | 'search';

interface Message {
  id: string;
  role: 'user' | 'model';
  text: string;
  timestamp: number;
  image?: string;
  groundingLinks?: { title: string; uri: string }[];
}

interface GeneratedImage {
  id: string;
  url: string;
  prompt: string;
  aspectRatio: string;
}

interface GeneratedVideo {
  id: string;
  url: string;
  prompt: string;
  status: 'processing' | 'ready';
}

const FRAME_RATE = 1; // For Live API video streaming
const JPEG_QUALITY = 0.6;

// --- Helper Functions ---
function encode(bytes: Uint8Array) {
  let binary = '';
  const len = bytes.byteLength;
  for (let i = 0; i < len; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function decode(base64: string) {
  const binaryString = atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

async function decodeAudioData(
  data: Uint8Array,
  ctx: AudioContext,
  sampleRate: number,
  numChannels: number,
): Promise<AudioBuffer> {
  const dataInt16 = new Int16Array(data.buffer);
  const frameCount = dataInt16.length / numChannels;
  const buffer = ctx.createBuffer(numChannels, frameCount, sampleRate);
  for (let channel = 0; channel < numChannels; channel++) {
    const channelData = buffer.getChannelData(channel);
    for (let i = 0; i < frameCount; i++) {
      channelData[i] = dataInt16[i * numChannels + channel] / 32768.0;
    }
  }
  return buffer;
}

const blobToBase64 = (blob: Blob): Promise<string> => {
  return new Promise((resolve, _) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const base64String = (reader.result as string).split(',')[1];
      resolve(base64String);
    };
    reader.readAsDataURL(blob);
  });
};

// --- Main Application Component ---
const App: React.FC = () => {
  const [activeTool, setActiveTool] = useState<Tool>('chat');
  const [apiKeySelected, setApiKeySelected] = useState(false);
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);

  // Check for API Key on mount (for Veo/Pro models)
  useEffect(() => {
    const checkKey = async () => {
      if (window.aistudio?.hasSelectedApiKey) {
        const hasKey = await window.aistudio.hasSelectedApiKey();
        setApiKeySelected(hasKey);
      }
    };
    checkKey();
  }, []);

  const handleSelectKey = async () => {
    if (window.aistudio?.openSelectKey) {
      await window.aistudio.openSelectKey();
      // Assume success as per guidelines to avoid race condition
      setApiKeySelected(true);
    } else {
      alert("Key selection is only available in the AI Studio environment.");
    }
  };

  return (
    <div className="flex h-screen bg-[#0a0a0c] text-slate-100 font-sans overflow-hidden">
      {/* Sidebar */}
      <aside className={`${isSidebarOpen ? 'w-64' : 'w-20'} transition-all duration-300 bg-[#121216] border-r border-white/5 flex flex-col z-20`}>
        <div className="p-6 flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center">
            <Layers className="w-5 h-5 text-white" />
          </div>
          {isSidebarOpen && <span className="font-bold text-lg tracking-tight">Studio G</span>}
        </div>

        <nav className="flex-1 px-4 space-y-2">
          <NavItem icon={<MessageSquare />} label="AI Chat" active={activeTool === 'chat'} onClick={() => setActiveTool('chat')} collapsed={!isSidebarOpen} />
          <NavItem icon={<ImageIcon />} label="Image Gen" active={activeTool === 'images'} onClick={() => setActiveTool('images')} collapsed={!isSidebarOpen} />
          <NavItem icon={<Video />} label="Video Production" active={activeTool === 'videos'} onClick={() => setActiveTool('videos')} collapsed={!isSidebarOpen} />
          <NavItem icon={<Mic />} label="Live Voice" active={activeTool === 'live'} onClick={() => setActiveTool('live')} collapsed={!isSidebarOpen} />
          <NavItem icon={<Search />} label="Grounding Search" active={activeTool === 'search'} onClick={() => setActiveTool('search')} collapsed={!isSidebarOpen} />
        </nav>

        <div className="p-4 border-t border-white/5 space-y-2">
          <button 
            onClick={handleSelectKey}
            className="w-full flex items-center gap-3 px-3 py-2 rounded-lg hover:bg-white/5 transition-colors text-slate-400 text-sm"
          >
            <Key className="w-4 h-4" />
            {isSidebarOpen && <span>{apiKeySelected ? 'Key Connected' : 'Connect Paid Key'}</span>}
          </button>
          <button 
            onClick={() => setIsSidebarOpen(!isSidebarOpen)}
            className="w-full flex items-center gap-3 px-3 py-2 rounded-lg hover:bg-white/5 transition-colors text-slate-400 text-sm"
          >
            <Settings className="w-4 h-4" />
            {isSidebarOpen && <span>Collapse Sidebar</span>}
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 relative flex flex-col bg-transparent overflow-hidden">
        {activeTool === 'chat' && <ChatTool />}
        {activeTool === 'images' && <ImageTool />}
        {activeTool === 'videos' && <VideoTool apiKeySelected={apiKeySelected} onSelectKey={handleSelectKey} />}
        {activeTool === 'live' && <LiveTool />}
        {activeTool === 'search' && <SearchTool />}
      </main>
    </div>
  );
};

// --- Tool Components ---

const ChatTool: React.FC = () => {
  const [messages, setMessages] = useState<Message[]>([
    { id: '1', role: 'model', text: 'Hello! I am Gemini. How can I assist you today?', timestamp: Date.now() }
  ]);
  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages, isTyping]);

  const sendMessage = async () => {
    if (!input.trim()) return;
    const userMsg: Message = { id: Date.now().toString(), role: 'user', text: input, timestamp: Date.now() };
    setMessages(prev => [...prev, userMsg]);
    setInput('');
    setIsTyping(true);

    try {
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      const response = await ai.models.generateContent({
        model: 'gemini-3-pro-preview',
        contents: [...messages.map(m => ({
          role: m.role === 'user' ? 'user' : 'model' as any,
          parts: [{ text: m.text }]
        })), { role: 'user', parts: [{ text: input }] }] as any,
        config: {
          thinkingConfig: { thinkingBudget: 32768 }
        }
      });

      const modelMsg: Message = {
        id: (Date.now() + 1).toString(),
        role: 'model',
        text: response.text || "I couldn't generate a response.",
        timestamp: Date.now()
      };
      setMessages(prev => [...prev, modelMsg]);
    } catch (error) {
      console.error(error);
      setMessages(prev => [...prev, { id: 'err', role: 'model', text: 'Error: Failed to connect to Gemini API.', timestamp: Date.now() }]);
    } finally {
      setIsTyping(false);
    }
  };

  return (
    <div className="flex flex-col h-full max-w-4xl mx-auto w-full px-6 py-8">
      <div className="flex-1 overflow-y-auto space-y-6 pr-4 scrollbar-hide" ref={scrollRef}>
        {messages.map(m => (
          <div key={m.id} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            <div className={`max-w-[80%] rounded-2xl p-4 ${m.role === 'user' ? 'bg-blue-600 text-white shadow-lg shadow-blue-500/10' : 'bg-[#1a1a21] border border-white/5'}`}>
              <p className="text-sm leading-relaxed whitespace-pre-wrap">{m.text}</p>
              <span className="text-[10px] opacity-40 mt-2 block">{new Date(m.timestamp).toLocaleTimeString()}</span>
            </div>
          </div>
        ))}
        {isTyping && (
          <div className="flex justify-start">
            <div className="bg-[#1a1a21] border border-white/5 rounded-2xl p-4 flex gap-1">
              <span className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
              <span className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
              <span className="w-1.5 h-1.5 bg-blue-500 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
            </div>
          </div>
        )}
      </div>

      <div className="mt-6 relative">
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && !e.shiftKey && (e.preventDefault(), sendMessage())}
          placeholder="Message Gemini Pro..."
          className="w-full bg-[#1a1a21] border border-white/10 rounded-2xl px-5 py-4 pr-14 text-sm focus:outline-none focus:border-blue-500/50 transition-all resize-none shadow-xl"
          rows={1}
        />
        <button 
          onClick={sendMessage}
          disabled={!input.trim() || isTyping}
          className="absolute right-3 bottom-3 p-2 bg-blue-600 rounded-xl hover:bg-blue-500 disabled:opacity-50 transition-all"
        >
          <Send className="w-5 h-5" />
        </button>
      </div>
    </div>
  );
};

const ImageTool: React.FC = () => {
  const [prompt, setPrompt] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);
  const [aspectRatio, setAspectRatio] = useState('1:1');
  const [images, setImages] = useState<GeneratedImage[]>([]);

  const generateImage = async () => {
    if (!prompt.trim()) return;
    setIsGenerating(true);
    try {
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      const response = await ai.models.generateContent({
        model: 'gemini-2.5-flash-image',
        contents: { parts: [{ text: prompt }] },
        config: { imageConfig: { aspectRatio: aspectRatio as any } }
      });

      const imagePart = response.candidates?.[0]?.content?.parts.find(p => p.inlineData);
      if (imagePart?.inlineData) {
        const newImg: GeneratedImage = {
          id: Date.now().toString(),
          url: `data:${imagePart.inlineData.mimeType};base64,${imagePart.inlineData.data}`,
          prompt,
          aspectRatio
        };
        setImages(prev => [newImg, ...prev]);
        setPrompt('');
      }
    } catch (error) {
      console.error(error);
      alert("Image generation failed. Try a different prompt.");
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <div className="p-8 h-full overflow-y-auto">
      <div className="max-w-4xl mx-auto space-y-8">
        <div className="bg-[#121216] p-6 rounded-3xl border border-white/5 shadow-2xl space-y-4">
          <h2 className="text-xl font-bold flex items-center gap-2">
            <ImageIcon className="text-purple-500" />
            Image Generation
          </h2>
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Describe the image you want to create..."
            className="w-full bg-black/40 border border-white/10 rounded-xl p-4 text-sm focus:outline-none focus:border-purple-500/50 transition-all min-h-[100px]"
          />
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex gap-2">
              {['1:1', '16:9', '9:16', '4:3'].map(ratio => (
                <button
                  key={ratio}
                  onClick={() => setAspectRatio(ratio)}
                  className={`px-3 py-1.5 text-xs rounded-lg border transition-all ${aspectRatio === ratio ? 'bg-purple-600 border-purple-400' : 'bg-white/5 border-white/10 text-slate-400'}`}
                >
                  {ratio}
                </button>
              ))}
            </div>
            <button
              onClick={generateImage}
              disabled={isGenerating || !prompt.trim()}
              className="px-6 py-2.5 bg-gradient-to-r from-purple-600 to-blue-600 rounded-xl font-medium hover:scale-105 transition-transform disabled:opacity-50 disabled:scale-100 flex items-center gap-2"
            >
              {isGenerating ? <Loader2 className="w-5 h-5 animate-spin" /> : 'Generate Image'}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {images.map(img => (
            <div key={img.id} className="group relative bg-[#121216] rounded-2xl overflow-hidden border border-white/5 aspect-square">
              <img src={img.url} className="w-full h-full object-cover" alt={img.prompt} />
              <div className="absolute inset-0 bg-black/60 opacity-0 group-hover:opacity-100 transition-opacity p-6 flex flex-col justify-end">
                <p className="text-sm line-clamp-2 text-white mb-4">{img.prompt}</p>
                <div className="flex gap-2">
                  <a href={img.url} download={`image-${img.id}.png`} className="flex-1 py-2 bg-white/20 rounded-lg text-xs font-medium backdrop-blur-md flex items-center justify-center gap-2 hover:bg-white/30 transition-colors">
                    <Download className="w-4 h-4" /> Download
                  </a>
                  <button 
                    onClick={() => setImages(prev => prev.filter(i => i.id !== img.id))}
                    className="p-2 bg-red-500/20 rounded-lg hover:bg-red-500/40 transition-colors"
                  >
                    <Trash2 className="w-4 h-4 text-red-400" />
                  </button>
                </div>
              </div>
            </div>
          ))}
          {isGenerating && (
            <div className="bg-[#121216] rounded-2xl border border-white/5 border-dashed flex flex-col items-center justify-center aspect-square text-slate-500 gap-4">
              <div className="w-12 h-12 rounded-full border-4 border-purple-500/20 border-t-purple-500 animate-spin" />
              <span className="text-xs">Visualizing your prompt...</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

const VideoTool: React.FC<{ apiKeySelected: boolean, onSelectKey: () => void }> = ({ apiKeySelected, onSelectKey }) => {
  const [prompt, setPrompt] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);
  const [video, setVideo] = useState<GeneratedVideo | null>(null);
  const [statusMessage, setStatusMessage] = useState('');

  const generateVideo = async () => {
    if (!prompt.trim()) return;
    setIsGenerating(true);
    setVideo(null);
    setStatusMessage('Initiating video model...');

    try {
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      let operation = await ai.models.generateVideos({
        model: 'veo-3.1-fast-generate-preview',
        prompt: prompt,
        config: {
          numberOfVideos: 1,
          resolution: '720p',
          aspectRatio: '16:9'
        }
      });

      setStatusMessage('Directing AI camera...');
      
      while (!operation.done) {
        await new Promise(resolve => setTimeout(resolve, 5000));
        setStatusMessage(prev => {
          const dots = prev.endsWith('...') ? '.' : (prev.endsWith('..') ? '...' : '..');
          return `Crafting frames${dots}`;
        });
        operation = await ai.operations.getVideosOperation({ operation: operation });
      }

      const downloadLink = operation.response?.generatedVideos?.[0]?.video?.uri;
      const res = await fetch(`${downloadLink}&key=${process.env.API_KEY}`);
      const blob = await res.blob();
      const videoUrl = URL.createObjectURL(blob);

      setVideo({
        id: Date.now().toString(),
        url: videoUrl,
        prompt: prompt,
        status: 'ready'
      });
    } catch (error: any) {
      console.error(error);
      if (error.message?.includes("entity was not found")) {
        onSelectKey();
      } else {
        alert("Video generation failed. Ensure your paid key is active.");
      }
    } finally {
      setIsGenerating(false);
      setStatusMessage('');
    }
  };

  if (!apiKeySelected) {
    return (
      <div className="flex flex-col items-center justify-center h-full p-8 text-center space-y-6">
        <div className="w-16 h-16 rounded-2xl bg-yellow-500/10 flex items-center justify-center">
          <Key className="w-8 h-8 text-yellow-500" />
        </div>
        <div className="max-w-md">
          <h2 className="text-2xl font-bold mb-2">Connect Your API Key</h2>
          <p className="text-slate-400 text-sm mb-6">
            Veo video generation requires a paid API key from a Google Cloud Project with billing enabled.
            Check <a href="https://ai.google.dev/gemini-api/docs/billing" target="_blank" className="text-blue-400 underline">billing documentation</a> for details.
          </p>
          <button 
            onClick={onSelectKey}
            className="px-8 py-3 bg-white text-black font-bold rounded-xl hover:bg-slate-200 transition-colors"
          >
            Select Paid Project Key
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="p-8 h-full overflow-y-auto">
      <div className="max-w-4xl mx-auto space-y-8">
        <div className="bg-[#121216] p-6 rounded-3xl border border-white/5 shadow-2xl space-y-4">
          <h2 className="text-xl font-bold flex items-center gap-2">
            <Video className="text-orange-500" />
            Veo Production Studio
          </h2>
          <input
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="A dramatic sunset over a futuristic city with flying vehicles..."
            className="w-full bg-black/40 border border-white/10 rounded-xl p-4 text-sm focus:outline-none focus:border-orange-500/50 transition-all"
          />
          <button
            onClick={generateVideo}
            disabled={isGenerating || !prompt.trim()}
            className="w-full py-3 bg-gradient-to-r from-orange-600 to-red-600 rounded-xl font-bold hover:scale-[1.01] transition-transform disabled:opacity-50 disabled:scale-100 flex items-center justify-center gap-2"
          >
            {isGenerating ? <Loader2 className="w-5 h-5 animate-spin" /> : <Play className="w-4 h-4 fill-current" />}
            {isGenerating ? 'Rendering Video...' : 'Produce Video'}
          </button>
        </div>

        {isGenerating && (
          <div className="bg-[#121216] p-12 rounded-3xl border border-white/5 flex flex-col items-center justify-center text-center gap-6">
            <div className="relative">
              <div className="w-20 h-20 rounded-full border-4 border-orange-500/20 border-t-orange-500 animate-spin" />
              <Video className="absolute inset-0 m-auto w-8 h-8 text-orange-500 animate-pulse" />
            </div>
            <div>
              <p className="text-lg font-medium text-white">{statusMessage}</p>
              <p className="text-xs text-slate-500 mt-2">High-quality video takes 2-5 minutes to render.</p>
            </div>
          </div>
        )}

        {video && (
          <div className="bg-[#121216] rounded-3xl overflow-hidden border border-white/5 shadow-2xl">
            <video src={video.url} controls className="w-full h-auto aspect-video bg-black" />
            <div className="p-6 bg-black/40 backdrop-blur-sm border-t border-white/5 flex items-center justify-between">
              <div>
                <p className="text-xs font-bold text-orange-500 uppercase tracking-widest mb-1">Generated Asset</p>
                <p className="text-sm text-slate-300 line-clamp-1">{video.prompt}</p>
              </div>
              <a href={video.url} download="veo-masterpiece.mp4" className="p-3 bg-white/10 rounded-xl hover:bg-white/20 transition-colors">
                <Download className="w-5 h-5" />
              </a>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

const LiveTool: React.FC = () => {
  const [isActive, setIsActive] = useState(false);
  const [history, setHistory] = useState<{ role: string, text: string }[]>([]);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sessionRef = useRef<any>(null);
  const audioContextInRef = useRef<AudioContext | null>(null);
  const audioContextOutRef = useRef<AudioContext | null>(null);
  const nextStartTimeRef = useRef(0);
  const sourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());

  const startSession = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: true });
      if (videoRef.current) videoRef.current.srcObject = stream;

      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      audioContextInRef.current = new AudioContext({ sampleRate: 16000 });
      audioContextOutRef.current = new AudioContext({ sampleRate: 24000 });
      const outputNode = audioContextOutRef.current.createGain();
      outputNode.connect(audioContextOutRef.current.destination);

      const sessionPromise = ai.live.connect({
        model: 'gemini-2.5-flash-native-audio-preview-12-2025',
        callbacks: {
          onopen: () => {
            setIsActive(true);
            const source = audioContextInRef.current!.createMediaStreamSource(stream);
            const scriptProcessor = audioContextInRef.current!.createScriptProcessor(4096, 1, 1);
            scriptProcessor.onaudioprocess = (e) => {
              const inputData = e.inputBuffer.getChannelData(0);
              const int16 = new Int16Array(inputData.length);
              for (let i = 0; i < inputData.length; i++) int16[i] = inputData[i] * 32768;
              const pcmBlob = {
                data: encode(new Uint8Array(int16.buffer)),
                mimeType: 'audio/pcm;rate=16000',
              };
              sessionPromise.then(s => s.sendRealtimeInput({ media: pcmBlob }));
            };
            source.connect(scriptProcessor);
            scriptProcessor.connect(audioContextInRef.current!.destination);
          },
          onmessage: async (msg: LiveServerMessage) => {
            const base64Audio = msg.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
            if (base64Audio) {
              const ctx = audioContextOutRef.current!;
              nextStartTimeRef.current = Math.max(nextStartTimeRef.current, ctx.currentTime);
              const buffer = await decodeAudioData(decode(base64Audio), ctx, 24000, 1);
              const source = ctx.createBufferSource();
              source.buffer = buffer;
              source.connect(outputNode);
              source.start(nextStartTimeRef.current);
              nextStartTimeRef.current += buffer.duration;
              sourcesRef.current.add(source);
              source.onended = () => sourcesRef.current.delete(source);
            }
            
            if (msg.serverContent?.outputTranscription) {
              const text = msg.serverContent.outputTranscription.text;
              setHistory(prev => {
                const last = prev[prev.length - 1];
                if (last?.role === 'model') return [...prev.slice(0, -1), { role: 'model', text: last.text + text }];
                return [...prev, { role: 'model', text }];
              });
            }
          },
          onclose: () => stopSession(),
          onerror: (e) => console.error("Live API Error:", e)
        },
        config: {
          responseModalities: [Modality.AUDIO],
          outputAudioTranscription: {},
          systemInstruction: "You are a friendly live assistant. Respond clearly and concisely to audio input."
        }
      });
      sessionRef.current = await sessionPromise;

      // Video frames
      const frameInterval = setInterval(async () => {
        if (!canvasRef.current || !videoRef.current || !sessionRef.current) return;
        const ctx = canvasRef.current.getContext('2d');
        if (!ctx) return;
        canvasRef.current.width = videoRef.current.videoWidth / 4;
        canvasRef.current.height = videoRef.current.videoHeight / 4;
        ctx.drawImage(videoRef.current, 0, 0, canvasRef.current.width, canvasRef.current.height);
        const blob = await new Promise<Blob | null>(r => canvasRef.current!.toBlob(r, 'image/jpeg', 0.5));
        if (blob) {
          const base64 = await blobToBase64(blob);
          sessionRef.current.sendRealtimeInput({ media: { data: base64, mimeType: 'image/jpeg' } });
        }
      }, 2000);

      (sessionRef.current as any).frameInterval = frameInterval;
    } catch (err) {
      console.error(err);
      alert("Microphone/Camera access required for Live API.");
    }
  };

  const stopSession = () => {
    if (sessionRef.current) {
      clearInterval((sessionRef.current as any).frameInterval);
      sessionRef.current.close();
      sessionRef.current = null;
    }
    if (audioContextInRef.current) audioContextInRef.current.close();
    if (audioContextOutRef.current) audioContextOutRef.current.close();
    sourcesRef.current.forEach(s => s.stop());
    sourcesRef.current.clear();
    if (videoRef.current?.srcObject) {
      (videoRef.current.srcObject as MediaStream).getTracks().forEach(t => t.stop());
    }
    setIsActive(false);
  };

  return (
    <div className="flex flex-col h-full bg-[#0a0a0c]">
      <div className="flex-1 relative overflow-hidden">
        <video ref={videoRef} autoPlay playsInline muted className="w-full h-full object-cover grayscale opacity-40 mix-blend-screen" />
        <canvas ref={canvasRef} className="hidden" />
        
        <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
          {!isActive ? (
            <button 
              onClick={startSession}
              className="pointer-events-auto px-10 py-4 bg-blue-600 rounded-full font-bold text-lg shadow-2xl shadow-blue-600/30 hover:scale-110 transition-transform flex items-center gap-3"
            >
              <Mic className="w-6 h-6" /> Start Live Conversation
            </button>
          ) : (
            <div className="space-y-12 flex flex-col items-center">
              <div className="flex gap-2">
                {[...Array(5)].map((_, i) => (
                  <div 
                    key={i} 
                    className="w-1 bg-blue-500 rounded-full animate-pulse" 
                    style={{ height: `${Math.random() * 40 + 20}px`, animationDelay: `${i * 150}ms` }} 
                  />
                ))}
              </div>
              <p className="text-xl font-light tracking-widest text-blue-400 animate-pulse">LISTENING & OBSERVING</p>
            </div>
          )}
        </div>

        {isActive && (
          <div className="absolute bottom-8 right-8">
            <button 
              onClick={stopSession}
              className="p-4 bg-red-600/80 hover:bg-red-600 rounded-full transition-colors backdrop-blur-md shadow-xl"
            >
              <X className="w-6 h-6" />
            </button>
          </div>
        )}
      </div>

      <div className="h-48 bg-[#121216] border-t border-white/5 p-6 overflow-y-auto">
        <h3 className="text-xs font-bold text-slate-500 uppercase tracking-widest mb-4">Transcription Log</h3>
        <div className="space-y-2">
          {history.length === 0 && <p className="text-slate-600 text-sm">No speech detected yet...</p>}
          {history.map((h, i) => (
            <p key={i} className="text-sm">
              <span className={`font-bold mr-2 ${h.role === 'model' ? 'text-blue-500' : 'text-slate-400'}`}>{h.role.toUpperCase()}:</span>
              <span className="text-slate-300">{h.text}</span>
            </p>
          ))}
        </div>
      </div>
    </div>
  );
};

const SearchTool: React.FC = () => {
  const [query, setQuery] = useState('');
  const [isSearching, setIsSearching] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const [links, setLinks] = useState<{ title: string; uri: string }[]>([]);

  const handleSearch = async () => {
    if (!query.trim()) return;
    setIsSearching(true);
    setResult(null);
    setLinks([]);

    try {
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      const response = await ai.models.generateContent({
        model: 'gemini-3-flash-preview',
        contents: query,
        config: {
          tools: [{ googleSearch: {} }]
        }
      });

      setResult(response.text || "No results found.");
      const chunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
      const extractedLinks = chunks
        .filter(c => c.web)
        .map(c => ({ title: c.web!.title, uri: c.web!.uri }));
      setLinks(extractedLinks);
    } catch (error) {
      console.error(error);
      alert("Search grounding failed.");
    } finally {
      setIsSearching(false);
    }
  };

  return (
    <div className="p-8 h-full overflow-y-auto">
      <div className="max-w-4xl mx-auto space-y-8">
        <div className="text-center space-y-2 mb-12">
          <h1 className="text-4xl font-bold tracking-tight bg-gradient-to-r from-blue-400 to-emerald-400 bg-clip-text text-transparent">Grounding Engine</h1>
          <p className="text-slate-400">Powered by Google Search for real-time accuracy.</p>
        </div>

        <div className="relative group">
          <div className="absolute -inset-1 bg-gradient-to-r from-blue-600 to-emerald-600 rounded-2xl blur opacity-25 group-hover:opacity-40 transition duration-1000"></div>
          <div className="relative bg-[#121216] rounded-2xl flex items-center p-2">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
              placeholder="Ask anything about current events, news, or science..."
              className="flex-1 bg-transparent border-none px-6 py-4 text-lg focus:outline-none"
            />
            <button 
              onClick={handleSearch}
              disabled={isSearching || !query.trim()}
              className="p-4 bg-white text-black rounded-xl hover:bg-slate-200 transition-colors disabled:opacity-50"
            >
              {isSearching ? <Loader2 className="w-6 h-6 animate-spin" /> : <Search className="w-6 h-6" />}
            </button>
          </div>
        </div>

        {(result || isSearching) && (
          <div className="bg-[#121216] p-8 rounded-3xl border border-white/5 space-y-6">
            {isSearching ? (
              <div className="space-y-4 animate-pulse">
                <div className="h-4 bg-white/5 rounded w-3/4" />
                <div className="h-4 bg-white/5 rounded w-full" />
                <div className="h-4 bg-white/5 rounded w-2/3" />
              </div>
            ) : (
              <>
                <div className="prose prose-invert max-w-none">
                  <p className="text-slate-300 leading-relaxed text-lg whitespace-pre-wrap">{result}</p>
                </div>
                {links.length > 0 && (
                  <div className="pt-6 border-t border-white/5">
                    <h4 className="text-xs font-bold text-slate-500 uppercase tracking-widest mb-4">Sources</h4>
                    <div className="flex flex-wrap gap-2">
                      {links.map((link, idx) => (
                        <a 
                          key={idx} 
                          href={link.uri} 
                          target="_blank" 
                          rel="noopener noreferrer"
                          className="px-4 py-2 bg-white/5 border border-white/10 rounded-full text-xs hover:bg-white/10 transition-colors flex items-center gap-2"
                        >
                          <Search className="w-3 h-3 text-emerald-500" />
                          {link.title}
                        </a>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

const NavItem: React.FC<{ icon: React.ReactNode, label: string, active: boolean, onClick: () => void, collapsed: boolean }> = ({ icon, label, active, onClick, collapsed }) => (
  <button 
    onClick={onClick}
    className={`w-full flex items-center gap-4 px-4 py-3 rounded-xl transition-all duration-200 group ${active ? 'bg-blue-600 text-white shadow-lg shadow-blue-600/20' : 'text-slate-400 hover:bg-white/5 hover:text-white'}`}
  >
    <div className={`${active ? 'scale-110' : 'group-hover:scale-110'} transition-transform`}>{icon}</div>
    {!collapsed && <span className="font-medium whitespace-nowrap">{label}</span>}
  </button>
);

// --- Initialization ---
const container = document.getElementById('root');
if (container) {
  const root = createRoot(container);
  root.render(<App />);
}
