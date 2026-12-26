using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using UnityEngine;

namespace EmoAnimLab
{
    public static class WavInput
    {
        public static string PickFile()
        {
#if UNITY_EDITOR
            string path = UnityEditor.EditorUtility.OpenFilePanel("Open speech recording", "", "wav");
            return string.IsNullOrEmpty(path) ? null : path;
#elif UNITY_STANDALONE_WIN
            const int capacity = 32768;
            var dialog = new OpenFileName
            {
                size = Marshal.SizeOf<OpenFileName>(),
                owner = GetActiveWindow(),
                filterIndex = 1,
                fileCapacity = capacity,
                flags = 0x80000 | 0x1000 | 0x800 | 0x8 | 0x4 // Explorer, existing file/path, keep working directory, hide read-only
            };
            try
            {
                dialog.filter = Marshal.StringToHGlobalUni("Wave audio (*.wav)\0*.wav\0");
                dialog.file = Marshal.AllocHGlobal(capacity * sizeof(char));
                Marshal.WriteInt16(dialog.file, 0);
                if (GetOpenFileNameW(ref dialog))
                    return Marshal.PtrToStringUni(dialog.file);
                if (CommDlgExtendedError() != 0)
                    throw new IOException("Windows could not open the WAV picker.");
                return null;
            }
            finally
            {
                Marshal.FreeHGlobal(dialog.file);
                Marshal.FreeHGlobal(dialog.filter);
            }
#else
            throw new PlatformNotSupportedException("Open WAV is available in Unity Editor and on Windows.");
#endif
        }

#if UNITY_STANDALONE_WIN && !UNITY_EDITOR
        [StructLayout(LayoutKind.Sequential)]
        private struct OpenFileName
        {
            public int size;
            public IntPtr owner, instance, filter, customFilter;
            public int customFilterCapacity, filterIndex;
            public IntPtr file;
            public int fileCapacity;
            public IntPtr fileTitle;
            public int titleCapacity;
            public IntPtr directory, title;
            public int flags;
            public ushort fileOffset, extensionOffset;
            public IntPtr defaultExtension, customData, hook, templateName, reserved;
            public int reservedValue, flagsEx;
        }

        [DllImport("user32.dll")]
        private static extern IntPtr GetActiveWindow();

        [DllImport("comdlg32.dll", ExactSpelling = true)]
        private static extern bool GetOpenFileNameW(ref OpenFileName dialog);

        [DllImport("comdlg32.dll")]
        private static extern uint CommDlgExtendedError();
#endif

        public static AudioClip Load(string path)
        {
            string localPath = Path.GetFullPath(path);
            if (localPath.StartsWith(@"\\", StringComparison.Ordinal))
                throw new IOException("Choose a local WAV file.");
            using var reader = new BinaryReader(File.OpenRead(localPath));
            Stream stream = reader.BaseStream;
            if (stream.Length < 12 || ReadTag(reader) != "RIFF")
                throw new InvalidDataException("Choose a RIFF WAV recording.");
            long end = reader.ReadUInt32() + 8L;
            if (ReadTag(reader) != "WAVE" || end > stream.Length)
                throw new InvalidDataException("Invalid or incomplete WAV header.");

            int channels = 0, frequency = 0, bits = 0, alignment = 0;
            bool floating = false;
            for (int chunk = 0; stream.Position + 8 <= end && chunk < 4096; chunk++)
            {
                string tag = ReadTag(reader);
                uint size = reader.ReadUInt32();
                long next = stream.Position + size;
                if (next > end)
                    throw new InvalidDataException("Incomplete WAV chunk.");
                if (tag == "fmt ")
                {
                    if (size < 16 || channels != 0)
                        throw new InvalidDataException("Invalid WAV format header.");
                    int format = reader.ReadUInt16();
                    channels = reader.ReadUInt16();
                    frequency = reader.ReadInt32();
                    int byteRate = reader.ReadInt32();
                    alignment = reader.ReadUInt16();
                    bits = reader.ReadUInt16();
                    if (format == 0xfffe && size >= 40)
                    {
                        // WAVEFORMATEXTENSIBLE stores the codec in a subformat GUID.
                        stream.Position += 8;
                        var codec = new Guid(reader.ReadBytes(16));
                        if (codec == new Guid("00000001-0000-0010-8000-00aa00389b71"))
                            format = 1;
                        if (codec == new Guid("00000003-0000-0010-8000-00aa00389b71"))
                            format = 3;
                    }
                    floating = format == 3 && bits == 32;
                    bool pcm = format == 1 && bits is 8 or 16 or 24 or 32;
                    if ((!pcm && !floating) || channels is < 1 or > 2 || frequency is < 8000 or > 96000)
                        throw new InvalidDataException("Use mono or stereo PCM or float32 WAV at 8–96 kHz.");
                    if (alignment != channels * (bits / 8) || byteRate != frequency * alignment)
                        throw new InvalidDataException("Inconsistent WAV sample format.");
                }
                else if (tag == "data")
                {
                    if (alignment == 0 || size == 0 || size % alignment != 0)
                        throw new InvalidDataException("Invalid WAV sample data.");
                    if (size > 180L * frequency * alignment)
                        throw new InvalidDataException("Choose a WAV recording up to 3 minutes long.");
                    int frames = (int)size / alignment;
                    var clip = AudioClip.Create(Path.GetFileName(localPath), frames, channels, frequency, false);
                    if (clip == null)
                        throw new IOException("Could not create the audio clip.");
                    try
                    {
                        Decode(reader, clip, bits / 8, floating);
                        return clip;
                    }
                    catch
                    {
                        UnityEngine.Object.Destroy(clip);
                        throw;
                    }
                }
                stream.Position = next + (size & 1);
            }
            throw new InvalidDataException("No WAV audio samples found.");
        }

        private static string ReadTag(BinaryReader reader) => Encoding.ASCII.GetString(reader.ReadBytes(4));

        private static void Decode(BinaryReader reader, AudioClip clip, int width, bool floating)
        {
            const int blockFrames = 16384;
            var samples = new float[blockFrames * clip.channels];
            var bytes = new byte[samples.Length * width];
            for (int frame = 0; frame < clip.samples; frame += blockFrames)
            {
                int count = Math.Min(blockFrames, clip.samples - frame) * clip.channels;
                if (count < samples.Length)
                    samples = new float[count];
                int filled = 0;
                while (filled < count * width)
                {
                    int read = reader.Read(bytes, filled, count * width - filled);
                    if (read == 0)
                        throw new InvalidDataException("Truncated WAV samples.");
                    filled += read;
                }
                for (int i = 0; i < count; i++)
                {
                    int offset = i * width;
                    float value = width switch
                    {
                        1 => (bytes[offset] - 128) / 128f,
                        2 => BitConverter.ToInt16(bytes, offset) / 32768f,
                        3 => (bytes[offset] | bytes[offset + 1] << 8 | (sbyte)bytes[offset + 2] << 16) / 8388608f,
                        4 when floating => BitConverter.ToSingle(bytes, offset),
                        _ => BitConverter.ToInt32(bytes, offset) / 2147483648f
                    };
                    if (!float.IsFinite(value))
                        throw new InvalidDataException("The WAV contains invalid floating-point samples.");
                    samples[i] = Mathf.Clamp(value, -1f, 1f);
                }
                if (!clip.SetData(samples, frame))
                    throw new IOException("Could not load audio samples into Unity.");
            }
        }
    }
}
