using UnityEngine;

public class CameraManager : MonoBehaviour
{
    public Camera dashboardCamera;
    public Camera followCamera;
    public Camera orbitCamera;

    void Start() { SetCamera(2); } // start with follow view

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.Alpha1)) SetCamera(1);
        if (Input.GetKeyDown(KeyCode.Alpha2)) SetCamera(2);
        if (Input.GetKeyDown(KeyCode.Alpha3)) SetCamera(3);
    }

    void SetCamera(int index)
    {
        dashboardCamera.gameObject.SetActive(index == 1);
        followCamera.gameObject.SetActive(index == 2);
        orbitCamera.gameObject.SetActive(index == 3);
        Debug.Log("Camera: " + index);
    }
}