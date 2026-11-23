/**
 * Copies Web Audio frames to the main thread as Float32 PCM.
 * No speech detection or microphone permissions are performed here.
 */
class CapturePCMProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const channels = inputs[0];
    if (channels && channels.length > 0) {
      const length = channels[0].length;
      const mono = new Float32Array(length);
      for (const channel of channels) {
        for (let i = 0; i < length; i++) mono[i] += channel[i] / channels.length;
      }
      this.port.postMessage(mono, [mono.buffer]);
    }
    return true;
  }
}
registerProcessor('capture-pcm', CapturePCMProcessor);
