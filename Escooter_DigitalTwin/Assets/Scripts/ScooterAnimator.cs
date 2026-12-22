using UnityEngine;

public class ScooterAnimator : MonoBehaviour
{
    public Transform wheelsObject;
    public float wheelRadius = 0.15f;

    /*void Update()
    {
        float speedMs = TCPReceiver.latestData.speed / 3.6f;
        float rotationSpeed = (speedMs / (2f * Mathf.PI * wheelRadius)) * 360f;
        float delta = rotationSpeed * Time.deltaTime;
        if (wheelsObject != null)
            wheelsObject.Rotate(delta, 0, 0);
    }*/
    void Update()
    {
        float speedMs = TCPReceiver.latestData.speed / 3.6f;
        float rotationSpeed = (speedMs / (2f * Mathf.PI * wheelRadius)) * 360f;
        float delta = rotationSpeed * Time.deltaTime;
        if (wheelsObject != null)
            wheelsObject.Rotate(delta, 0, 0, Space.Self); // change axis here while testing
    }
}