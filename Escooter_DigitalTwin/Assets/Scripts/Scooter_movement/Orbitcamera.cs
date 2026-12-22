using UnityEngine;

public class OrbitCamera : MonoBehaviour
{
    public Transform target;
    public float distance = 5f;
    public float orbitSpeed = 3f;

    private float currentX = 0f;
    private float currentY = 20f;

    void Update()
    {
        if (Input.GetMouseButton(0))
        {
            currentX += Input.GetAxis("Mouse X") * orbitSpeed;
            currentY -= Input.GetAxis("Mouse Y") * orbitSpeed;
            currentY = Mathf.Clamp(currentY, 2f, 80f);
        }
        distance -= Input.GetAxis("Mouse ScrollWheel") * 5f;
        distance = Mathf.Clamp(distance, 2f, 15f);
    }

    void LateUpdate()
    {
        if (target == null) return;
        Quaternion rotation = Quaternion.Euler(currentY, currentX, 0);
        Vector3 pos = target.position - (rotation * Vector3.forward * distance);
        pos.y = Mathf.Max(pos.y, 0.3f);
        transform.position = pos;
        transform.LookAt(target.position + Vector3.up * 1f);
    }
}