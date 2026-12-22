package com.vignettescanner.app

import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.chaquo.python.Python
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var statusView: TextView
    private lateinit var outputView: TextView
    private val executor = Executors.newSingleThreadExecutor()

    private val pickImage = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            runScan(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(40, 60, 40, 40)
            setBackgroundColor(Color.WHITE)
        }

        val title = TextView(this).apply {
            text = "Vignette Scanner"
            textSize = 24f
            setTextColor(Color.BLACK)
        }

        val scanBtn = Button(this).apply {
            text = "Pick Vignette Photo"
            setOnClickListener { pickImage.launch("image/*") }
        }

        statusView = TextView(this).apply {
            text = "Ready. Select a photo of green vignettes."
            textSize = 14f
            setPadding(0, 24, 0, 16)
            setTextColor(Color.DKGRAY)
        }

        outputView = TextView(this).apply {
            text = ""
            textSize = 14f
            setTextColor(Color.BLACK)
        }

        val scroll = ScrollView(this).apply {
            addView(
                outputView,
                ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                )
            )
        }

        root.addView(title)
        root.addView(scanBtn)
        root.addView(statusView)
        root.addView(scroll, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f
        ))

        setContentView(root)
    }

    private fun runScan(uri: Uri) {
        statusView.text = "Scanning image (first run loads OCR engine)..."
        outputView.text = ""

        executor.execute {
            try {
                val tempFile = File(cacheDir, "scan_input.jpg")
                contentResolver.openInputStream(uri)?.use { input ->
                    tempFile.outputStream().use { output -> input.copyTo(output) }
                }

                val py = Python.getInstance()
                val bridge = py.getModule("bridge")
                val rawJson = bridge.callAttr("scan_image", tempFile.absolutePath).toString()
                val data = JSONObject(rawJson)

                val sb = StringBuilder()
                sb.appendLine("Vignettes found: ${data.getInt("count")}")
                sb.appendLine()
                sb.appendLine("=== SUMMARY ===")

                val summary = data.getJSONArray("summary")
                for (i in 0 until summary.length()) {
                    val g = summary.getJSONObject(i)
                    val warn = if (g.getBoolean("warning")) " ⚠ PPA DIFFERS" else ""
                    sb.appendLine("${g.getString("name")} ${g.getString("dose")} (x${g.getInt("qty")})$warn")
                    val ppas = g.getJSONArray("ppas")
                    for (j in 0 until ppas.length()) {
                        val p = ppas.getJSONObject(j)
                        val price = if (p.isNull("ppa")) "—" else String.format("%.2f", p.getDouble("ppa"))
                        sb.appendLine("   • PPA: $price (x${p.getInt("qty")})")
                    }
                }

                sb.appendLine()
                sb.appendLine("=== EACH VIGNETTE ===")
                val rows = data.getJSONArray("rows")
                for (i in 0 until rows.length()) {
                    val r = rows.getJSONObject(i)
                    val state = if (r.getBoolean("ok")) "OK" else "CHECK"
                    val price = if (r.isNull("ppa")) "—" else String.format("%.2f", r.getDouble("ppa"))
                    sb.appendLine("#${i + 1} [${state}] ${r.getString("name")} ${r.getString("dose")} — $price")
                }

                runOnUiThread {
                    statusView.text = "Done."
                    outputView.text = sb.toString()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    statusView.text = "Error: ${e.javaClass.simpleName}"
                    outputView.text = e.message ?: "Unknown error"
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        executor.shutdown()
    }
}
