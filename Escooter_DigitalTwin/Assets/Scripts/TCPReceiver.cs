using UnityEngine;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;

public class DTData
{
    public float speed = 0f;
    public float rpm = 0f;
    public float motor_temp = 25f;
    public float soc = 100f;
    public float remaining_range = 35f;
    public float torque = 0f;
    public float throttle = 0f;
}

public class TCPReceiver : MonoBehaviour
{
    public static DTData latestData = new DTData();
    private TcpListener listener;
    private Thread receiveThread;
    public int port = 5005;
    private string rawJson = "";
    private bool newDataAvailable = false;

    void Start()
    {
        receiveThread = new Thread(ReceiveData);
        receiveThread.IsBackground = true;
        receiveThread.Start();
        Debug.Log("TCPReceiver started on port " + port);
    }

    void Update()
    {
        if (newDataAvailable)
        {
            try
            {
                latestData = JsonUtility.FromJson<DTData>(rawJson);
                newDataAvailable = false;
            }
            catch { }
        }
    }

    void ReceiveData()
    {
        listener = new TcpListener(IPAddress.Any, port);
        listener.Start();
        Debug.Log("Listening...");
        while (true)
        {
            try
            {
                TcpClient client = listener.AcceptTcpClient();
                NetworkStream stream = client.GetStream();
                byte[] buffer = new byte[4096];
                int bytesRead = stream.Read(buffer, 0, buffer.Length);
                rawJson = Encoding.UTF8.GetString(buffer, 0, bytesRead);
                newDataAvailable = true;
                client.Close();
            }
            catch { }
        }
    }

    void OnDestroy()
    {
        if (listener != null) listener.Stop();
        if (receiveThread != null) receiveThread.Abort();
    }
}